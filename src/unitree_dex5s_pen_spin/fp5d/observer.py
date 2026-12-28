# SPDX-License-Identifier: BSD-3-Clause
"""Fixed Dex5s right-hand pen tracking. Publish palm_link poses without driving the hand."""

import argparse
import csv
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .camera import load_calibration, rgbd_stream
from .poses import reference_pose
from .segmentation import (
    MODELS,
    PROFILES,
    OrangePen,
    build_predictor,
    registration_mask,
)
from .selection import CYLINDER_TYPES, SelectedCylinder, cylinder_mesh


def _valid_pose(T):
    return T is not None and T.shape == (4, 4) and np.isfinite(T).all() and T[2, 3] > 0 and np.linalg.norm(T[:3, 2]) > 1e-8


def register(estimator, rgb, depth_mm, K, mask):
    mask = mask.astype(np.uint8) * 255
    result = estimator.register((rgb, depth_mm.astype("f") * 0.001, mask, K), n_hypotheses=42, n_refine=4)
    T = result.pose.copy()
    return T if _valid_pose(T) else None


def track(estimator, rgb, depth_mm, K, n_refine=2):
    result = estimator.track((rgb, depth_mm.astype("f") * 0.001, K), n_refine=n_refine)
    T = result.pose.copy()
    return T if _valid_pose(T) else None


def cylinder_pose(estimator, rgb, depth, K, mask, diameter, *, tracked=False, track_refine=2):
    """Check FP against the observed surface in camera millimetres."""
    y, x = np.nonzero(mask)
    z = depth[y, x]
    points = np.column_stack(((x - K[0, 2]) * z / K[0, 0], (y - K[1, 2]) * z / K[1, 1], z))

    def supported(pose):
        if pose is None:
            return False
        axis = pose[:3, 2]
        offset = points - pose[:3, 3] * 1000
        # Both meshes are 250 mm long. Allow one radius of surface noise.
        residual = offset - np.clip(offset @ axis, -125, 125)[:, None] * axis
        return np.median(np.linalg.norm(residual, axis=1)) <= diameter

    if tracked and track_refine > 0 and hasattr(estimator, "track"):
        tracked_pose = track(estimator, rgb, depth, K, n_refine=track_refine)
        if supported(tracked_pose):
            return tracked_pose, tracked_pose, "Track"
    raw = register(estimator, rgb, depth, K, mask)
    if supported(raw):
        return raw, raw, "FP"
    retry = register(estimator, rgb, depth * mask, K, mask)
    if supported(retry):
        return raw, retry, "Retry"
    return raw, None, "Rejected"


def supported_from_depth(pose, depth, K, diameter, min_points=60):
    """Check the tracked 250 mm cylinder against depth pixels in its projected band."""
    if pose is None:
        return False
    axis = pose[:3, 2]
    center = pose[:3, 3]
    a = center - 0.125 * axis
    b = center + 0.125 * axis
    if a[2] <= 0 or b[2] <= 0:
        return False
    pa = K @ a
    pb = K @ b
    ua = pa[:2] / pa[2]
    ub = pb[:2] / pb[2]
    radius_px = diameter * 0.0005 * max(K[0, 0], K[1, 1]) / min(a[2], b[2]) + 3
    height, width = depth.shape
    x0 = max(int(np.floor(min(ua[0], ub[0]) - radius_px)), 0)
    x1 = min(int(np.ceil(max(ua[0], ub[0]) + radius_px)) + 1, width)
    y0 = max(int(np.floor(min(ua[1], ub[1]) - radius_px)), 0)
    y1 = min(int(np.ceil(max(ua[1], ub[1]) + radius_px)) + 1, height)
    if x1 <= x0 or y1 <= y0:
        return False
    roi = depth[y0:y1, x0:x1]
    ys, xs = np.nonzero((roi > 150) & (roi < 1250))
    if xs.size < min_points:
        return False
    px = xs + x0
    py = ys + y0
    du, dv = ub - ua
    length2 = du * du + dv * dv
    if length2 > 0:
        t = np.clip(((px - ua[0]) * du + (py - ua[1]) * dv) / length2, 0, 1)
    else:
        t = np.zeros(px.shape)
    band = np.hypot(px - (ua[0] + t * du), py - (ua[1] + t * dv)) <= radius_px
    if band.sum() < min_points:
        return False
    z = roi[ys[band], xs[band]].astype(float)
    points = np.column_stack((
        (px[band] - K[0, 2]) * z / K[0, 0],
        (py[band] - K[1, 2]) * z / K[1, 1],
        z,
    ))
    offset = points - center * 1000
    residual = offset - np.clip(offset @ axis, -125, 125)[:, None] * axis
    return bool(np.median(np.linalg.norm(residual, axis=1)) <= diameter)


SPIKE_JUMP_M = 0.045
SPIKE_WINDOW_S = 0.15


class Observer:
    def __init__(self, T_palm_color, clip):
        self.T = T_palm_color
        self.clip = clip
        self.rotation = Rotation.from_quat(reference_pose(clip)[3:]) if self.T is not None else None
        self.camera_pose = None
        self.last_accepted = None
        self.last_stamp = None
        self.missed = True
        self.outlier = None

    def cylinder(self, number, stamp, pose, mode=None):
        return self.push(number, stamp, pose, mode)

    def push(self, number, stamp, pose, mode=None):
        if pose is None:
            self.missed = True
            self.outlier = None
            return self.message(stamp, None, mode or "Rejected")
        if self._outlier(stamp, pose):
            self.outlier = pose.copy()
            return self.message(stamp, None, "Rejected")
        self.last_accepted = pose.copy()
        self.last_stamp = stamp
        self.missed = False
        self.outlier = None
        return self.message(stamp, pose, mode or "FP")

    def _outlier(self, stamp, pose):
        if self.last_accepted is None or self.missed:
            return False
        if stamp - self.last_stamp >= SPIKE_WINDOW_S:
            return False
        center = pose[:3, 3]
        if np.linalg.norm(center - self.last_accepted[:3, 3]) <= SPIKE_JUMP_M:
            return False
        return self.outlier is None or np.linalg.norm(center - self.outlier[:3, 3]) > SPIKE_JUMP_M

    def message(self, ts, current, mode="Rejected"):
        self.camera_pose = current
        if self.T is None:
            return None
        msg = {
            "timestamp": ts,
            "clip": self.clip,
            "frame": "palm_link",
            "quaternion_order": "wxyz",
            "valid": False,
            "mode": mode,
        }
        if current is None:
            return msg
        c = current[:3, 3]
        pos = self.T[:3, :3] @ c + self.T[:3, 3]
        n = self.T[:3, :3] @ current[:3, 2]
        n /= np.linalg.norm(n)
        # shortcut: after >90 degrees unseen, reinitialize at the clip start.
        x = self.rotation.as_matrix()[:, 0]
        if x @ n < 0:
            n = -n
        # Shortest rotation transporting the previous policy +X onto the measured shaft.
        delta = Rotation.from_quat(np.r_[np.cross(x, n), 1 + x @ n])
        self.rotation = delta * self.rotation
        msg.update(
            valid=True,
            pen={"position": pos.tolist(), "quaternion": np.roll(self.rotation.as_quat(), 1).tolist()},
        )
        return msg


class Stats:
    MODES = ("Track", "FP", "Retry", "Rejected", "NoMask")

    def __init__(self, period=2.0):
        self.period = period
        self.reset(time.monotonic())

    def reset(self, now):
        self.start = now
        self.frames = 0
        self.age = 0.0
        self.sam = 0.0
        self.fp = 0.0
        self.counts = dict.fromkeys(self.MODES, 0)

    def add(self, stamp, mode, sam_ms, fp_ms):
        self.frames += 1
        self.age += (time.time() - stamp) * 1000
        self.sam += sam_ms
        self.fp += fp_ms
        self.counts[mode] = self.counts.get(mode, 0) + 1

    def report(self, now):
        elapsed = now - self.start
        if self.frames == 0 or elapsed < self.period:
            return
        n = self.frames
        counts = " ".join(f"{k}={v}" for k, v in self.counts.items())
        print(
            f"[fp5d] {n / elapsed:.1f} Hz | age={self.age / n:.0f}ms | "
            f"sam={self.sam / n:.0f}ms fp={self.fp / n:.0f}ms | {counts}",
            flush=True,
        )
        self.reset(now)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--mesh", type=Path, help="Centered pen mesh in metres; required for --pen orange")
    parser.add_argument("--fp-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=5565)
    parser.add_argument("--pen", choices=PROFILES, required=True)
    parser.add_argument(
        "--cylinder-type",
        choices=CYLINDER_TYPES,
        help="Lock the cylinder mesh to black-ring (18 mm) or pink-ends (16 mm). Required with --pen cylinder",
    )
    parser.add_argument("--model", choices=MODELS, default="large")
    parser.add_argument("--sam-root", type=Path, required=True)
    parser.add_argument(
        "--preview-only", action="store_true", help="Camera only, no calibration or publisher"
    )
    parser.add_argument("--metrics", type=Path, help="Write cylinder camera results to a new CSV file")
    parser.add_argument(
        "--track-refine",
        type=int,
        default=2,
        help="Refinement iterations for continuous cylinder tracking; 0 forces per-frame register()",
    )
    parser.add_argument(
        "--sam-interval",
        type=int,
        default=2,
        help="Run SAM 2.1 every N frames while cylinder tracking is healthy; 1 runs every frame",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.track_refine < 0:
        parser.error("--track-refine must be non-negative")
    if args.sam_interval < 1:
        parser.error("--sam-interval must be at least 1")
    serial = saved_K = None
    interactive = args.pen == "cylinder"
    if not interactive and args.mesh is None:
        parser.error("--pen orange requires --mesh")
    if interactive and not args.cylinder_type:
        parser.error("--pen cylinder requires --cylinder-type black-ring or pink-ends")
    if args.cylinder_type and not interactive:
        parser.error("--cylinder-type requires --pen cylinder")
    if args.metrics and not interactive:
        parser.error("--metrics requires --pen cylinder")
    show = interactive or args.preview_only
    T = None
    if not args.preview_only:
        serial, T, saved_K = load_calibration(args.calibration)
    observer = Observer(T, args.clip)
    stats = Stats()
    if show:
        from .preview import preview
    import pyrealsense2 as rs
    import torch
    import zmq
    from foundation_pose_nvidia import (
        Estimator,
        EstimatorOptions,
        Precision,
        RuntimeConfig,
    )

    root = args.fp_root.resolve()

    mesh = args.mesh
    profile = args.pen
    if interactive:
        mesh = cylinder_mesh(args.cylinder_type)
        diameter, _ = CYLINDER_TYPES[args.cylinder_type]
        profile = f"{args.cylinder_type} {diameter}mm"
        print(f"Loading FP mesh {mesh.name}", flush=True)
    opts = EstimatorOptions(
        mesh.resolve(strict=True),
        root / "weights/refiner_net.onnx",
        root / "weights/score_net.onnx",
        root / "engine_cache/pen",
    )
    runtime = RuntimeConfig(
        max_image_width=912, max_image_height=512, batch_size=42, tensorrt_precision=Precision.FP16
    )
    cv.setNumThreads(1)
    with ExitStack() as stack:
        if args.metrics:
            log = stack.enter_context(args.metrics.open("x", newline="", buffering=1))
            metrics = csv.writer(log)
            metrics.writerow(["frame", "timestamp", "status", "raw_z_mm", "final_z_mm", "age_ms"])
        stack.enter_context(torch.inference_mode())
        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        predictor = build_predictor(args.sam_root, args.model)
        estimator = stack.enter_context(Estimator(opts, runtime))
        if interactive:
            from .preview import rgb_point

            tracker = SelectedCylinder(predictor)
            clicks = []

            def clicked(event, x, y, flags, data):
                positive = event == cv.EVENT_LBUTTONDOWN
                point = rgb_point(x, y)
                if point is not None and (positive or (editing and event == cv.EVENT_RBUTTONDOWN)):
                    clicks.append((point, int(positive)))

            editing = False
            fp_tracked = False
            last_mask = None
            since_sam = 0
        else:
            tracker = OrangePen(predictor, partial(register, estimator))
        if show:
            mode = "Camera preview" if args.preview_only else f"Publisher {args.clip}"
            title = f"FP5D | {profile} | SAM 2.1 {args.model} | {mode} | R reset | Q quit"
            stack.callback(cv.destroyAllWindows)
            if interactive:
                cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
                cv.setMouseCallback(title, clicked)
        if not args.preview_only:
            pub = stack.enter_context(zmq.Context.instance().socket(zmq.PUB))
            pub.bind(f"tcp://127.0.0.1:{args.port}")
        with rgbd_stream(serial, saved_K) as (pipe, serial, K):
            K = K.astype(np.float32)
            align = rs.align(rs.stream.color)
            if not args.preview_only:
                print(f"RealSense {serial} -> palm_link ({args.clip}) on 127.0.0.1:{args.port}", flush=True)
            while True:
                frames = align.process(pipe.wait_for_frames())
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color:
                    continue
                if color.get_frame_timestamp_domain() not in (
                    rs.timestamp_domain.global_time,
                    rs.timestamp_domain.system_time,
                ):
                    raise RuntimeError("RealSense RGB timestamps must be synchronized to host time")
                stamp = color.get_timestamp() / 1000
                if not np.isfinite(stamp) or abs(time.time() - stamp) > 1:
                    raise RuntimeError("RGB clock out of sync or capture stalled")
                pose = raw = msg = mask = None
                mode = "NoMask"
                status = ""
                sam_ms = fp_ms = 0.0
                number = color.get_frame_number()
                if depth:
                    rgb = np.asanyarray(color.get_data())
                    d = np.asanyarray(depth.get_data())
                    if interactive:
                        if (
                            fp_tracked
                            and args.track_refine > 0
                            and since_sam < args.sam_interval - 1
                            and last_mask is not None
                        ):
                            start = time.perf_counter()
                            pose = track(estimator, rgb, d, K, n_refine=args.track_refine)
                            fp_ms += (time.perf_counter() - start) * 1000
                            if pose is not None and supported_from_depth(pose, d, K, diameter):
                                raw = pose
                                mask = last_mask
                                mode = "Track"
                                status = "SAM skip | Track"
                                since_sam += 1
                            else:
                                fp_tracked = False
                                pose = raw = None
                    if mode == "NoMask":
                        start = time.perf_counter()
                        mask, status = tracker.update(rgb, d, K)
                        sam_ms += (time.perf_counter() - start) * 1000
                        since_sam = 0
                        if mask is not None:
                            last_mask = mask
                            valid, reg_mode = registration_mask(args.pen, rgb, d, mask)
                            if valid.sum() > 150:
                                if interactive:
                                    start = time.perf_counter()
                                    raw, pose, mode = cylinder_pose(
                                        estimator,
                                        rgb,
                                        d,
                                        K,
                                        valid,
                                        diameter,
                                        tracked=fp_tracked,
                                        track_refine=args.track_refine,
                                    )
                                    fp_ms += (time.perf_counter() - start) * 1000
                                    fp_tracked = pose is not None
                                    status += f" | {mode}"
                                else:
                                    start = time.perf_counter()
                                    pose = register(estimator, rgb, d, K, valid)
                                    fp_ms += (time.perf_counter() - start) * 1000
                                    raw = pose
                                    mode = "FP" if pose is not None else "Rejected"
                                    status += f" | FP: {reg_mode}"
                            else:
                                fp_tracked = False
                                mode = "Rejected"
                                status += " | Low depth coverage"
                        else:
                            fp_tracked = False
                            mode = "NoMask"
                elif interactive:
                    fp_tracked = False
                    last_mask = None
                msg = observer.push(number, stamp, pose, mode)
                if interactive:
                    pose = observer.camera_pose
                    if depth:
                        if args.metrics and tracker.target is not None:
                            metrics.writerow([
                                number, stamp, status, "" if raw is None else raw[2, 3] * 1000,
                                "" if pose is None else pose[2, 3] * 1000, (time.time() - stamp) * 1000,
                            ])
                        if raw is not None:
                            status += f" | Raw {raw[2, 3] * 1000:.0f}"
                if not args.preview_only:
                    pub.send_json(msg, allow_nan=False)
                    stats.add(stamp, msg["mode"], sam_ms, fp_ms)
                    stats.report(time.monotonic())
                if show:
                    if not depth:
                        continue
                    cv.imshow(title, preview(rgb, d, K, mask, pose, args.pen, status))
                    key = cv.waitKey(1)
                    if interactive and (clicks or key == ord("r")):
                        fp_tracked = False
                        last_mask = None
                        since_sam = 0
                        observer = Observer(T, args.clip)
                        tracker.reset()
                        editing = True
                        if clicks and not tracker.choose(title, rgb, d, K, clicks):
                            break
                        editing = False
                        clicks.clear()
                        continue
                    if key == ord("r"):
                        tracker.active = False
                    if key in (27, ord("q")) or cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) < 1:
                        break
                    if args.preview_only:
                        continue


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
