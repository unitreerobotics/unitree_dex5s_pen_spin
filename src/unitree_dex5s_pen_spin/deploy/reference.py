"""Reference clip tables, training-parity preprocessing, and playback clock."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.hand.core.dex5s_limits import joint_limit_values
from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S
from unitree_dex5s_pen_spin.tasks.pen_spin.config.constants import (
    TRACKING_CLIP_WRIST_TO_PALM_QUAT,
)
from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset

from .config import (
    COMMAND_DIM,
    CTRL_DT,
    FLIPPED_JOINTS,
    INIT_HOLD_TICKS,
    PEN_POS_BOUND_M,
    load_joint_parameters,
)
from .kinematics import reference_tips
from .obs import encode_pen_pose_6d

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECIPE_PATH = REPO_ROOT / "data" / "recipe.json"
DEFAULT_CLIPS_ROOT = REPO_ROOT / "data"
DEFAULT_PARAMETERS_PATH = PRODUCTION_DEX5S.parameters_path


@dataclass(frozen=True)
class ClipReference:
    """Retargeted palm-frame reference table for one motion clip."""

    clip_id: str
    joint_pos: np.ndarray
    object_pose: np.ndarray
    pen_features: np.ndarray
    link_pos: np.ndarray
    command: np.ndarray
    frame_dt: float = CTRL_DT


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unit_quat_f32(quaternion):
    values = np.asarray(quaternion, dtype=np.float32)
    squared = np.sum(values * values, axis=-1, keepdims=True, dtype=np.float32)
    norm = np.sqrt(np.asarray(squared, dtype=np.float32), dtype=np.float32)
    return (values / norm).astype(np.float32)


def _quat_mul_f32(left, right):
    x1, y1, z1, w1 = [left[..., index] for index in range(4)]
    x2, y2, z2, w2 = [right[..., index] for index in range(4)]
    half = np.float32(0.5)
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = half * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return np.stack((x, y, z, w), axis=-1).astype(np.float32)


def _quat_inv_f32(quaternion):
    conjugate = np.concatenate((-quaternion[..., :3], quaternion[..., 3:4]), axis=-1)
    norm_squared = np.sum(quaternion * quaternion, axis=-1, keepdims=True, dtype=np.float32)
    denominator = np.clip(norm_squared, np.float32(1e-9), None).astype(np.float32)
    return (conjugate.astype(np.float32) / denominator).astype(np.float32)


def _cross_f32(left, right):
    return np.stack(
        (
            left[..., 1] * right[..., 2] - left[..., 2] * right[..., 1],
            left[..., 2] * right[..., 0] - left[..., 0] * right[..., 2],
            left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0],
        ),
        axis=-1,
    ).astype(np.float32)


def _quat_apply_f32(quaternion, vector):
    xyz = quaternion[..., :3]
    scalar = quaternion[..., 3:4]
    tangent = _cross_f32(xyz, vector) * np.float32(2.0)
    return (vector + scalar * tangent + _cross_f32(xyz, tangent)).astype(np.float32)


def _palm_relative_pose(wrist_pose_w, object_pose_w):
    wrist = np.asarray(wrist_pose_w, dtype=np.float32)
    pen = np.asarray(object_pose_w, dtype=np.float32)
    palm = _unit_quat_f32(wrist[:, 3:][..., [1, 2, 3, 0]])
    correction = _unit_quat_f32(np.asarray(TRACKING_CLIP_WRIST_TO_PALM_QUAT, dtype=np.float32))
    palm = _quat_mul_f32(palm, np.broadcast_to(correction, palm.shape))
    orientation = _unit_quat_f32(pen[:, 3:][..., [1, 2, 3, 0]])
    inverse = _quat_inv_f32(palm)
    relative_quat = _quat_mul_f32(inverse, orientation)
    relative_pos = _quat_apply_f32(inverse, (pen[:, :3] - wrist[:, :3]).astype(np.float32))
    return np.concatenate((relative_pos, relative_quat), axis=-1).astype(np.float32)


def load_clip_reference(
    clip_id,
    *,
    recipe_path=DEFAULT_RECIPE_PATH,
    clips_root=DEFAULT_CLIPS_ROOT,
    parameters_path=DEFAULT_PARAMETERS_PATH,
):
    """Load one clip, retarget its joints, and build its 91-D reference command."""
    dataset = load_dataset(recipe_path, root=clips_root, verify=False)
    for clip in dataset.clips:
        if _sha256_file(clip.path) != clip.sha256:
            raise ValueError(f"SHA-256 mismatch for {clip.path}")
    selected = next(
        (
            clip
            for clip in dataset.clips
            if clip.path.stem == clip_id or clip.clip_id == clip_id
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"Unknown clip {clip_id!r}. Use a name such as clip_002.")
    if dataset.frame_dt != CTRL_DT:
        raise ValueError(f"Expected clip frame_dt={CTRL_DT}, got {dataset.frame_dt}")

    with np.load(selected.path, allow_pickle=False) as archive:
        if "joint_names" in archive and tuple(archive["joint_names"]) != DEX5S_JOINT_ORDER:
            raise ValueError(f"{selected.path} has incompatible joint names or order")
        qpos = np.asarray(archive["reference_qpos"], dtype=np.float32)
        wrist = np.asarray(archive["wrist_pose_w"], dtype=np.float32)
        pen = np.asarray(archive["object_pose_w"], dtype=np.float32)
    if qpos.ndim != 2 or qpos.shape[1] != len(DEX5S_JOINT_ORDER) or not len(qpos):
        raise ValueError(f"Unexpected joint array in {selected.path} with shape {qpos.shape}")
    if wrist.shape != (len(qpos), 7) or pen.shape != (len(qpos), 7):
        raise ValueError(f"Unexpected pose array shapes in {selected.path}")
    if not (np.isfinite(qpos).all() and np.isfinite(wrist).all() and np.isfinite(pen).all()):
        raise ValueError(f"Non-finite reference values in {selected.path}")

    reference_rad, scales, _ = load_joint_parameters(parameters_path)
    # The trainer evaluates centered_half_range_v1 in float32 for clip clamping.
    clip_limits = np.asarray(
        joint_limit_values(reference_rad.astype(np.float32), scales.astype(np.float32)),
        dtype=np.float32,
    )
    flip_signs = np.array(
        [-1.0 if name in FLIPPED_JOINTS else 1.0 for name in DEX5S_JOINT_ORDER],
        dtype=np.float32,
    )
    retargeted = (qpos * flip_signs).astype(np.float32)
    joint_pos = np.where(
        retargeted < clip_limits[:, 0],
        clip_limits[:, 0],
        np.where(retargeted > clip_limits[:, 1], clip_limits[:, 1], retargeted),
    ).astype(np.float32)

    object_pose = _palm_relative_pose(wrist, pen)
    pen_features = np.stack(
        [encode_pen_pose_6d(pose, PEN_POS_BOUND_M) for pose in object_pose], axis=0
    ).astype(np.float32)
    link_pos = reference_tips(joint_pos)
    command = np.concatenate(
        (joint_pos, pen_features, link_pos.reshape(len(joint_pos), -1)), axis=1
    ).astype(np.float32)
    if command.shape[1] != COMMAND_DIM:
        raise ValueError(
            f"Reference command has width {command.shape[1]}, expected {COMMAND_DIM}"
        )
    return ClipReference(
        clip_id=selected.path.stem,
        joint_pos=joint_pos,
        object_pose=object_pose,
        pen_features=pen_features,
        link_pos=link_pos,
        command=command,
        frame_dt=dataset.frame_dt,
    )


def compute_reference_signature(clips):
    """Hash concatenated clip tables exactly like the training start manifest."""
    clips = tuple(clips)
    if not clips:
        raise ValueError("Reference signature requires at least one clip")
    digest = hashlib.sha256()
    for field in ("joint_pos", "object_pose", "link_pos"):
        values = np.concatenate(
            [getattr(clip, field) for clip in clips], axis=0
        ).astype(np.float32)
        digest.update(values.tobytes())
    trajectory_end = np.cumsum(
        [len(clip.joint_pos) for clip in clips], dtype=np.int64
    )
    digest.update(trajectory_end.tobytes())
    return digest.hexdigest()


class ClipClock:
    """Frame-0 hold followed by one reference frame per control tick."""

    def __init__(self, clip_length, hold_ticks=INIT_HOLD_TICKS):
        self.clip_length = int(clip_length)
        self.hold_ticks = int(hold_ticks)
        if self.clip_length < 1:
            raise ValueError("clip_length must be positive")
        if self.hold_ticks < 1:
            raise ValueError("hold_ticks must be positive")
        self.tick = 0

    @property
    def total_ticks(self):
        return self.hold_ticks + self.clip_length - 1

    @property
    def done(self):
        return self.tick >= self.total_ticks

    def frame_at(self, tick):
        """Return the reference frame for a zero-based control tick."""
        return min(max(int(tick) - self.hold_ticks + 1, 0), self.clip_length - 1)

    @property
    def frame(self):
        return self.frame_at(self.tick)

    def step(self):
        """Return the current frame and advance one control tick."""
        frame = self.frame
        self.tick += 1
        return frame

    def reset(self):
        self.tick = 0
