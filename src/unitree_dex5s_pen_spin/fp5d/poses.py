# SPDX-License-Identifier: BSD-3-Clause
"""Read palm-local FP5D packets and compare them to this repo's clip coordinates."""

import argparse
import hashlib
import json
import time
from contextlib import closing

import numpy as np
from scipy.spatial.transform import Rotation

from ..rl.policy import ROOT
from ..tasks.pen_spin.config.constants import TRACKING_CLIP_WRIST_TO_PALM_QUAT
from ..tasks.pen_spin.dataset import load_dataset


def reference_pose(clip, frame=0):
    """Mirror _read_clip without loading Isaac Lab into the camera process."""
    dataset = load_dataset(ROOT / "data/recipe.json", verify=False)
    selected = next((item for item in dataset.clips if item.path.stem == clip), None)
    if selected is None:
        raise ValueError(f"Unknown clip {clip!r}. Use a name such as clip_002.")
    # Only the selected clip is read. Python 3.10 vision environments lack hashlib.file_digest.
    if hashlib.sha256(selected.path.read_bytes()).hexdigest() != selected.sha256:
        raise ValueError(f"SHA-256 mismatch for {selected.path}")
    with np.load(selected.path, allow_pickle=False) as data:
        objects = data["object_pose_w"]
        if not 0 <= frame < len(objects):
            raise ValueError(f"Frame outside {clip}")
        wrist, pen = data["wrist_pose_w"][frame], objects[frame]
    palm = Rotation.from_quat(np.roll(wrist[3:], -1)) * Rotation.from_quat(TRACKING_CLIP_WRIST_TO_PALM_QUAT)
    rotation = palm.inv() * Rotation.from_quat(np.roll(pen[3:], -1))
    return np.r_[palm.inv().apply(pen[:3] - wrist[:3]), rotation.as_quat()]


class PoseReceiver:
    """Keep the last valid acquisition for at most max_age seconds, even during dropouts."""

    def __init__(self, endpoint, clip, max_age=0.50):
        import zmq

        if not np.isfinite(max_age) or max_age <= 0:
            raise ValueError("pose max_age must be finite and positive")
        self.clip = clip
        self.max_age = max_age
        self.pose = None
        self.timestamp = self.received = -np.inf
        self.error = "Waiting for FP5D"
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.subscribe(b"")
        try:
            self.socket.connect(endpoint)
        except zmq.ZMQError:
            self.close()
            raise

    def close(self):
        self.socket.close(linger=0)

    def _update(self, msg, now, mono):
        if (
            not isinstance(msg, dict)
            or msg.get("frame") != "palm_link"
            or msg.get("quaternion_order") != "wxyz"
        ):
            raise ValueError("Expected palm_link and wxyz")
        if msg.get("clip") != self.clip:
            raise ValueError(f"Observer must use --clip {self.clip}")
        stamp = float(msg["timestamp"])
        if not np.isfinite(stamp) or not -0.05 <= now - stamp <= self.max_age:
            raise ValueError("Stale or unsynchronized FP5D timestamp")
        if msg.get("valid") is not True or stamp <= self.timestamp:
            return
        pos = np.asarray(msg["pen"]["position"], dtype=np.float32)
        quat = np.asarray(msg["pen"]["quaternion"], dtype=np.float64)
        if (
            pos.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(pos).all()
            or not np.isfinite(quat).all()
            or not 1e-8 <= np.linalg.norm(quat) < np.inf
        ):
            raise ValueError("Expected a finite XYZ position and nonzero wxyz quaternion")
        # Wire quaternions are wxyz. Isaac Lab 3 and Viser's set_pose use xyzw here.
        self.pose = np.r_[pos, Rotation.from_quat(np.roll(quat, -1)).as_quat()]
        self.timestamp, self.received = stamp, mono
        self.error = "No fresh FP5D pose"

    def latest(self):
        import zmq

        try:
            msg = self.socket.recv_json(flags=zmq.NOBLOCK)
            self._update(msg, time.time(), time.monotonic())
        except zmq.Again:
            pass
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.error = str(exc)
        if (
            -0.05 <= time.time() - self.timestamp <= self.max_age
            and time.monotonic() - self.received <= self.max_age
        ):
            return self.pose
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--pose-endpoint", default="tcp://127.0.0.1:5565")
    parser.add_argument("--pose-max-age", type=float, default=0.50)
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive")
    ref = reference_pose(args.clip, args.frame)
    axis = Rotation.from_quat(ref[3:]).as_matrix()[:, 0]
    print(json.dumps({"reference_palm_xyzw": ref.tolist()}), flush=True)
    with closing(PoseReceiver(args.pose_endpoint, args.clip, args.pose_max_age)) as receiver:
        tick = time.monotonic()
        deadline = tick + args.duration
        while time.monotonic() < deadline:
            pose = receiver.latest()
            if pose is None:
                result = {"valid": False, "error": receiver.error}
            else:
                direction = Rotation.from_quat(pose[3:]).as_matrix()[:, 0]
                result = {
                    "valid": True,
                    "pose_palm_xyzw": pose.tolist(),
                    "pose_age_ms": 1000 * (time.time() - receiver.timestamp),
                    "reference_distance_mm": 1000 * np.linalg.norm(pose[:3] - ref[:3]),
                    "reference_angle_deg": np.degrees(np.arccos(np.clip(axis @ direction, -1, 1))),
                }
            print(json.dumps(result, allow_nan=False), flush=True)
            tick = max(tick + 0.02, time.monotonic())
            time.sleep(max(0, min(tick, deadline) - time.monotonic()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
