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
from .sam3_detector import (
    DEFAULT_DETECT_INTERVAL_S,
    DEFAULT_PALM_RADIUS_M,
    DEFAULT_REJECT_REACQUIRE,
    DEFAULT_SAM3_CKPT,
    DEFAULT_SAM3_PROMPTS,
    AutoCylinder,
    Sam3Detector,
)
from .segmentation import (
    MODELS,
    PROFILES,
    OrangePen,
    build_predictor,
    registration_mask,
)
from .selection import (
    CYLINDER_TYPES,
    CylinderColorAligner,
    SelectedCylinder,
    cylinder_geometry,
    cylinder_mesh,
    validate_cylinder_sections,
)


MAX_CLOCK_OFFSET_S = 1.0


def normalize_frame_timestamp(raw_stamp_ms, now):
    stamp = float(raw_stamp_ms) / 1000.0
    now = float(now)
    if not np.isfinite(stamp) or abs(now - stamp) > MAX_CLOCK_OFFSET_S:
        raise RuntimeError("RGB clock out of sync or capture stalled")
    return min(stamp, now)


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


AXIAL_OVERHANG_MM = 15.0
TRACK_RADIAL_RATIO = 0.72
TRACK_AXIAL_CENTER_MM = 12.0
TRACK_MIN_SPAN_RATIO = 0.55


def _local_diameter(abs_z, diameter, sections):
    if not sections:
        return diameter
    out = np.full(abs_z.shape, float(sections[-1][1]), dtype=float)
    for limit, diam in reversed(sections[:-1]):
        out = np.where(abs_z <= limit, float(diam), out)
    return out


def cylinder_pose(
    estimator,
    rgb,
    depth,
    K,
    mask,
    diameter,
    *,
    length=250.0,
    sections=None,
    tracked=False,
    track_refine=2,
):
    """Check FP against the observed surface in camera millimetres."""
    sections = validate_cylinder_sections(sections)
    y, x = np.nonzero(mask)
    z = depth[y, x]
    points = np.column_stack(((x - K[0, 2]) * z / K[0, 0], (y - K[1, 2]) * z / K[1, 1], z))
    half = length * 0.5

    def supported(pose, *, check_center=False):
        if pose is None or points.shape[0] == 0:
            return False
        axis = pose[:3, 2]
        offset = points - pose[:3, 3] * 1000
        proj = offset @ axis
        # Allow one local radius of surface noise along the cylinder profile.
        axial = np.clip(proj, -half, half)
        residual = offset - axial[:, None] * axis
        limit = _local_diameter(np.abs(axial), diameter, sections)
        max_radial = TRACK_RADIAL_RATIO if check_center else 1.0
        if np.median(np.linalg.norm(residual, axis=1) / limit) > max_radial:
            return False
        if check_center:
            radial = np.linalg.norm(offset - proj[:, None] * axis, axis=1)
            inlier_proj = proj[radial <= limit]
            if inlier_proj.size == 0:
                return False
            lo, hi = np.percentile(inlier_proj, (2.0, 98.0))
            if lo < -(half + AXIAL_OVERHANG_MM) or hi > half + AXIAL_OVERHANG_MM:
                return False
            if hi - lo >= TRACK_MIN_SPAN_RATIO * length:
                if abs(0.5 * (lo + hi)) > TRACK_AXIAL_CENTER_MM:
                    return False
        return True

    if tracked and track_refine > 0 and hasattr(estimator, "track"):
        tracked_pose = track(estimator, rgb, depth * mask, K, n_refine=track_refine)
        if supported(tracked_pose, check_center=True):
            return tracked_pose, tracked_pose, "Track"
    raw = register(estimator, rgb, depth, K, mask)
    if supported(raw):
        return raw, raw, "FP"
    retry = register(estimator, rgb, depth * mask, K, mask)
    if supported(retry):
        return raw, retry, "Retry"
    return raw, None, "Rejected"


def supported_from_depth(pose, depth, K, diameter, min_points=60, *, length=250.0, sections=None):
    """Check the tracked cylinder against depth pixels in its projected band."""
    if pose is None:
        return False
    sections = validate_cylinder_sections(sections)
    axis = pose[:3, 2]
    center = pose[:3, 3]
    half = length * 0.5
    half_m = half * 0.001
    a = center - half_m * axis
    b = center + half_m * axis
    if a[2] <= 0 or b[2] <= 0:
        return False
    pa = K @ a
    pb = K @ b
    ua = pa[:2] / pa[2]
    ub = pb[:2] / pb[2]
    scale_px = 0.0005 * max(K[0, 0], K[1, 1]) / min(a[2], b[2])
    max_diameter = max(d for _, d in sections) if sections else diameter
    max_radius_px = max_diameter * scale_px + 3
    height, width = depth.shape
    x0 = max(int(np.floor(min(ua[0], ub[0]) - max_radius_px)), 0)
    x1 = min(int(np.ceil(max(ua[0], ub[0]) + max_radius_px)) + 1, width)
    y0 = max(int(np.floor(min(ua[1], ub[1]) - max_radius_px)), 0)
    y1 = min(int(np.ceil(max(ua[1], ub[1]) + max_radius_px)) + 1, height)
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
    radius_px = _local_diameter(np.abs(t - 0.5) * length, diameter, sections) * scale_px + 3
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
    axial = np.clip(offset @ axis, -half, half)
    residual = offset - axial[:, None] * axis
    limit = _local_diameter(np.abs(axial), diameter, sections)
    return bool(np.median(np.linalg.norm(residual, axis=1) / limit) <= 1.0)


SPIKE_JUMP_M = 0.045
SPIKE_WINDOW_S = 0.15
VELOCITY_RESET_GAP_S = 0.30
VELOCITY_EMA_ALPHA = 0.6
MAX_EXTRAP_ANGULAR_SPEED_RAD_S = 18.0
MAX_EXTRAP_ANGLE_RAD = float(np.radians(75.0))
MAX_VELOCITY_UPDATE_ANGLE_RAD = float(np.radians(90.0))
DIRECTED_CONFIRM_GAP_S = 0.12
DIRECTED_CONFIRM_COS = -0.5


def _rodrigues_rotate(axis, rotvec):
    axis = np.asarray(axis, dtype=np.float64)
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return axis
    k = rotvec / angle
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    rotated = (
        axis * cos_a
        + np.cross(k, axis) * sin_a
        + k * (float(np.dot(k, axis)) * (1.0 - cos_a))
    )
    norm = float(np.linalg.norm(rotated))
    return rotated / norm if norm > 1e-8 else axis


def _predict_axis(last_axis, omega, dt, *, max_extrap_rad=MAX_EXTRAP_ANGLE_RAD):
    if dt is None or dt <= 1e-6:
        return last_axis
    rotvec = np.asarray(omega, dtype=np.float64) * dt
    angle = float(np.linalg.norm(rotvec))
    if angle > max_extrap_rad:
        rotvec = rotvec * (max_extrap_rad / angle)
    return _rodrigues_rotate(last_axis, rotvec)


def _update_angular_velocity(omega, prev_axis, next_axis, dt):
    cross = np.cross(prev_axis, next_axis)
    s = float(np.linalg.norm(cross))
    c = float(np.clip(np.dot(prev_axis, next_axis), -1.0, 1.0))
    angle = float(np.arctan2(s, c))
    if angle < 1e-4:
        return (1.0 - VELOCITY_EMA_ALPHA) * omega
    if angle >= MAX_VELOCITY_UPDATE_ANGLE_RAD:
        return np.zeros(3, dtype=np.float64)
    inst = (cross / s) * (angle / dt)
    inst_norm = float(np.linalg.norm(inst))
    if inst_norm > MAX_EXTRAP_ANGULAR_SPEED_RAD_S:
        inst = inst * (MAX_EXTRAP_ANGULAR_SPEED_RAD_S / inst_norm)
    updated = VELOCITY_EMA_ALPHA * inst + (1.0 - VELOCITY_EMA_ALPHA) * omega
    updated_norm = float(np.linalg.norm(updated))
    if updated_norm > MAX_EXTRAP_ANGULAR_SPEED_RAD_S:
        updated = updated * (MAX_EXTRAP_ANGULAR_SPEED_RAD_S / updated_norm)
    return updated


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
        self._last_axis_ts = None
        self._omega = np.zeros(3, dtype=np.float64)
        self._pending_directed_flip = False

    def cylinder(self, number, stamp, pose, mode=None, *, directed=False):
        return self.push(number, stamp, pose, mode, directed=directed)

    def push(self, number, stamp, pose, mode=None, *, directed=False):
        if pose is None:
            self.missed = True
            self.outlier = None
            return self.message(stamp, None, mode or "Rejected", directed=directed)
        if self._outlier(stamp, pose):
            self.outlier = pose.copy()
            return self.message(stamp, None, "Rejected", directed=directed)
        self.last_accepted = pose.copy()
        self.last_stamp = stamp
        self.missed = False
        self.outlier = None
        return self.message(stamp, pose, mode or "FP", directed=directed)

    def _outlier(self, stamp, pose):
        if self.last_accepted is None or self.missed:
            return False
        if stamp - self.last_stamp >= SPIKE_WINDOW_S:
            return False
        center = pose[:3, 3]
        if np.linalg.norm(center - self.last_accepted[:3, 3]) <= SPIKE_JUMP_M:
            return False
        return self.outlier is None or np.linalg.norm(center - self.outlier[:3, 3]) > SPIKE_JUMP_M

    def message(self, ts, current, mode="Rejected", *, directed=False):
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
            "directed": bool(directed),
        }
        if current is None:
            self._pending_directed_flip = False
            return msg
        c = current[:3, 3]
        pos = self.T[:3, :3] @ c + self.T[:3, 3]
        n = self.T[:3, :3] @ current[:3, 2]
        n /= np.linalg.norm(n)
        rotation = self.rotation.as_matrix()
        x = rotation[:, 0]
        dt = None if self._last_axis_ts is None else float(ts) - self._last_axis_ts
        if dt is not None and (dt < 0.0 or dt > VELOCITY_RESET_GAP_S):
            self._omega = np.zeros(3, dtype=np.float64)
            dt = None
            self._pending_directed_flip = False
        pred_x = _predict_axis(x, self._omega, dt)
        emitted_directed = bool(directed)
        if directed:
            short_flip = (
                dt is not None
                and 1e-6 < dt < DIRECTED_CONFIRM_GAP_S
                and float(pred_x @ n) < DIRECTED_CONFIRM_COS
            )
            if short_flip:
                if not self._pending_directed_flip:
                    self._pending_directed_flip = True
                    n = -n
                    emitted_directed = False
                else:
                    self._pending_directed_flip = False
                    emitted_directed = True
            else:
                self._pending_directed_flip = False
                emitted_directed = True
        else:
            self._pending_directed_flip = False
            if float(pred_x @ n) < 0.0:
                n = -n
            emitted_directed = False
        msg["directed"] = emitted_directed
        dot = float(np.clip(x @ n, -1.0, 1.0))
        if dot <= -1.0 + 1e-9:
            delta = Rotation.from_quat(np.r_[rotation[:, 1], 0.0])
        else:
            delta = Rotation.from_quat(np.r_[np.cross(x, n), 1.0 + dot])
        # Shortest rotation transporting the previous policy +X onto the measured shaft.
        self.rotation = delta * self.rotation
        if dt is not None and dt > 1e-6:
            self._omega = _update_angular_velocity(self._omega, x, n, dt)
        self._last_axis_ts = float(ts)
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
        help=f"Lock the cylinder mesh to one of: {', '.join(CYLINDER_TYPES)}. Required with --pen cylinder",
    )
    parser.add_argument(
        "--seed",
        choices=("click", "sam3"),
        default="click",
        help="Cylinder seeding mode: manual click (default) or automatic SAM 3 detection",
    )
    parser.add_argument(
        "--sam3-ckpt",
        type=Path,
        default=DEFAULT_SAM3_CKPT,
        help="Path to sam3.pt checkpoint (used with --seed sam3)",
    )
    parser.add_argument(
        "--sam3-prompts",
        default=",".join(DEFAULT_SAM3_PROMPTS),
        help="Comma-separated SAM 3 text prompts",
    )
    parser.add_argument(
        "--sam3-threshold",
        type=float,
        default=0.35,
        help="SAM 3 detection confidence threshold in (0, 1)",
    )
    parser.add_argument(
        "--palm-radius-m",
        type=float,
        default=DEFAULT_PALM_RADIUS_M,
        help="SAM 3 candidate radius around the palm frame origin in metres",
    )
    parser.add_argument(
        "--detect-interval",
        type=float,
        default=DEFAULT_DETECT_INTERVAL_S,
        help="Minimum seconds between SAM 3 auto-detection attempts",
    )
    parser.add_argument(
        "--preview-port",
        type=int,
        default=0,
        help="Serve annotated and raw JPEG previews on 127.0.0.1:<port>; 0 disables",
    )
    parser.add_argument(
        "--color-align",
        action="store_true",
        help="Align cylinder +Z toward the blue end of a bicolor pen (cylinder mode only)",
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
        default=0,
        help=(
            "Refinement iterations for optional experimental continuous cylinder tracking; "
            "0 (default) runs per-frame register()"
        ),
    )
    parser.add_argument(
        "--sam-interval",
        type=int,
        default=1,
        help="Run SAM 2.1 every N frames while cylinder tracking is healthy; 1 (default) runs every frame",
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
    if not (0.0 < args.sam3_threshold < 1.0):
        parser.error("--sam3-threshold must be between 0 and 1")
    if args.palm_radius_m <= 0.0:
        parser.error("--palm-radius-m must be positive")
    if args.detect_interval < 0.0:
        parser.error("--detect-interval must be non-negative")
    if not 0 <= args.preview_port <= 65535:
        parser.error("--preview-port must be between 0 and 65535")
    serial = saved_K = None
    interactive = args.pen == "cylinder"
    if not interactive and args.mesh is None:
        parser.error("--pen orange requires --mesh")
    if interactive and not args.cylinder_type:
        parser.error(f"--pen cylinder requires --cylinder-type ({', '.join(CYLINDER_TYPES)})")
    if args.cylinder_type and not interactive:
        parser.error("--cylinder-type requires --pen cylinder")
    if args.metrics and not interactive:
        parser.error("--metrics requires --pen cylinder")
    if args.color_align and not interactive:
        parser.error("--color-align requires --pen cylinder")
    show = interactive or args.preview_only
    T = None
    if not args.preview_only:
        try:
            serial, T, saved_K = load_calibration(args.calibration)
        except FileNotFoundError:
            parser.error(
                f"Calibration file not found: {args.calibration}. "
                "Copy src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.example.json "
                "to src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json "
                "(or pass FP5D_CALIBRATION=/path/to/file.json or --preview-only) "
                "and fill in serial and T_palm_color_m per docs/DEPLOYMENT.md."
            )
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
        length, sections = cylinder_geometry(args.cylinder_type)
        profile = f"{args.cylinder_type} {diameter:g}mm"
        print(f"Loading FP mesh {mesh.name}", flush=True)
    sam3_detector = None
    if interactive and args.seed == "sam3":
        prompts = tuple(p.strip() for p in args.sam3_prompts.split(",") if p.strip())
        if not prompts:
            parser.error("--sam3-prompts must contain at least one prompt")
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            parser.error(
                "--seed sam3 requires a CUDA device (torch.cuda.is_available() is False); "
                "use --seed click on CPU hosts"
            )
        print(f"Loading SAM 3 detector ({args.sam3_ckpt.name}, prompts={prompts})", flush=True)
        try:
            sam3_detector = Sam3Detector(
                args.sam3_ckpt,
                prompts,
                threshold=args.sam3_threshold,
            )
        except FileNotFoundError:
            parser.error(
                f"SAM 3 checkpoint not found: {args.sam3_ckpt}. "
                "Place sam3.pt at ~/.cache/sam3/sam3.pt, set SAM3_CKPT=/path/to/sam3.pt "
                "(or pass --sam3-ckpt), or use --seed click."
            )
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

            tracker = (
                AutoCylinder(
                    predictor,
                    sam3_detector,
                    T_palm_color=T,
                    palm_radius_m=args.palm_radius_m,
                    detect_interval_s=args.detect_interval,
                )
                if sam3_detector is not None
                else SelectedCylinder(predictor)
            )
            color_aligner = CylinderColorAligner() if args.color_align else None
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
            fp_reject_streak = 0
        else:
            tracker = OrangePen(predictor, partial(register, estimator))
            color_aligner = None
        preview_server = None
        if args.preview_port > 0:
            from .preview import PreviewServer

            preview_server = stack.enter_context(PreviewServer(args.preview_port))
        if show:
            mode = "Camera preview" if args.preview_only else f"Publisher {args.clip}"
            seed_tag = "SAM 3 + " if sam3_detector is not None else ""
            title = f"FP5D | {profile} | {seed_tag}SAM 2.1 {args.model} | {mode} | R reset | Q quit"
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
                stamp = normalize_frame_timestamp(color.get_timestamp(), time.time())
                pose = raw = msg = mask = rgb = None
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
                            if pose is not None and supported_from_depth(
                                pose, d, K, diameter, length=length, sections=sections
                            ):
                                raw = pose
                                mask = last_mask
                                mode = "Track"
                                status = "SAM skip | Track"
                                since_sam += 1
                                fp_reject_streak = 0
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
                                        length=length,
                                        sections=sections,
                                        tracked=fp_tracked,
                                        track_refine=args.track_refine,
                                    )
                                    fp_ms += (time.perf_counter() - start) * 1000
                                    fp_tracked = pose is not None
                                    if fp_tracked:
                                        fp_reject_streak = 0
                                    elif sam3_detector is not None:
                                        fp_reject_streak += 1
                                        if fp_reject_streak >= DEFAULT_REJECT_REACQUIRE:
                                            fp_reject_streak = 0
                                            last_mask = None
                                            tracker.reset("SAM3: re-acquiring after FP reject")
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
                                if sam3_detector is not None:
                                    fp_reject_streak += 1
                                    if fp_reject_streak >= DEFAULT_REJECT_REACQUIRE:
                                        fp_reject_streak = 0
                                        last_mask = None
                                        tracker.reset("SAM3: re-acquiring after FP reject")
                        else:
                            fp_tracked = False
                            if sam3_detector is not None and tracker.target is None:
                                fp_reject_streak = 0
                            mode = "NoMask"
                elif interactive:
                    fp_tracked = False
                    fp_reject_streak = 0
                    last_mask = None
                if color_aligner is not None and pose is not None and rgb is not None:
                    pose = color_aligner.align(pose, rgb, K, mask=mask, depth_mm=d)
                directed = bool(
                    color_aligner is not None
                    and pose is not None
                    and rgb is not None
                    and color_aligner.has_lock
                )
                msg = observer.push(number, stamp, pose, mode, directed=directed)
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
                if show or preview_server is not None:
                    if not depth:
                        continue
                    geometry_profile = args.cylinder_type if interactive else None
                    if sam3_detector is not None:
                        frame = preview(
                            rgb, d, K, mask, pose, args.pen, status,
                            auto_seed=True, profile=geometry_profile,
                        )
                    elif geometry_profile is not None:
                        frame = preview(
                            rgb, d, K, mask, pose, args.pen, status, profile=geometry_profile
                        )
                    else:
                        frame = preview(rgb, d, K, mask, pose, args.pen, status)
                    if preview_server is not None:
                        preview_server.update(frame, rgb)
                    if show:
                        cv.imshow(title, frame)
                        key = cv.waitKey(1)
                        if interactive and (clicks or key == ord("r")):
                            fp_tracked = False
                            fp_reject_streak = 0
                            last_mask = None
                            since_sam = 0
                            observer = Observer(T, args.clip)
                            if color_aligner is not None:
                                color_aligner.reset()
                            tracker.reset()
                            editing = True
                            if clicks and not tracker.choose(title, rgb, d, K, clicks):
                                break
                            if hasattr(pipe, "poll_for_frames"):
                                while pipe.poll_for_frames():
                                    pass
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
