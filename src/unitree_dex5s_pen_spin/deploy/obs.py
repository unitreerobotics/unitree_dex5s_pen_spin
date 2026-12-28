"""Observation encoding matching the training 50 Hz actor contract."""

from __future__ import annotations

import numpy as np

from .config import (
    COMMAND_DIM,
    DEX5S_JOINT_ORDER,
    JOINT_VEL_SCALE,
    PEN_POS_BOUND_M,
)

_JOINT_COUNT = len(DEX5S_JOINT_ORDER)
_PEN_FEATURE_DIM = 6


def _encode_center(position, bound_m):
    values = np.asarray(position, dtype=np.float32)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite 3D pen position")
    if not np.isfinite(bound_m) or bound_m <= 0:
        raise ValueError("bound_m must be finite and positive")
    bound = np.float32(bound_m)
    return (np.tanh(values / bound) * bound).astype(np.float32)


def _cross_f32(left, right):
    return np.array(
        (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ),
        dtype=np.float32,
    )


def _axis_from_quaternion_xyzw(quaternion):
    values = np.asarray(quaternion, dtype=np.float32)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite xyzw quaternion")
    norm = np.sqrt(np.sum(values * values, dtype=np.float32))
    if not norm > 0:
        raise ValueError("Pen quaternion must be nonzero")
    unit_quaternion = (values / norm).astype(np.float32)
    xyz = unit_quaternion[:3]
    scalar = unit_quaternion[3]
    unit = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tangent = _cross_f32(xyz, unit) * np.float32(2.0)
    return (unit + scalar * tangent + _cross_f32(xyz, tangent)).astype(np.float32)


def encode_pen_position_axis_6d(position, axis, bound_m=PEN_POS_BOUND_M):
    """Encode a palm-frame pen position and directed shaft axis as six values."""
    direction = np.asarray(axis, dtype=np.float32)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("Expected a finite 3D pen shaft axis")
    norm = np.sqrt(np.sum(direction * direction, dtype=np.float32))
    if not norm > 0:
        raise ValueError("Pen shaft axis must be nonzero")
    center = _encode_center(position, bound_m)
    return np.concatenate((center, (direction / norm).astype(np.float32)))


def encode_pen_pose_6d(pose_xyzw, bound_m=PEN_POS_BOUND_M):
    """Encode a palm-frame pen pose (position plus xyzw quaternion) as six values."""
    if (
        isinstance(pose_xyzw, (tuple, list))
        and len(pose_xyzw) == 2
        and np.shape(pose_xyzw[0]) == (3,)
        and np.shape(pose_xyzw[1]) == (4,)
    ):
        position, quaternion = pose_xyzw
    else:
        pose = np.asarray(pose_xyzw, dtype=np.float64)
        if pose.shape != (7,):
            raise ValueError("Expected a 7-element xyzw pen pose")
        position, quaternion = pose[:3], pose[3:]
    center = _encode_center(position, bound_m)
    axis = _axis_from_quaternion_xyzw(quaternion)
    return np.concatenate((center, axis))


def _vector(name, values, size):
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def build_policy_observation(
    command_91,
    q_model,
    dq_model,
    pen_6d_or_pose_xyzw,
    last_raw_action,
):
    """Assemble the 163-D actor observation in the training column order."""
    command = _vector("command_91", command_91, COMMAND_DIM)
    joint_pos = _vector("q_model", q_model, _JOINT_COUNT)
    joint_vel = _vector("dq_model", dq_model, _JOINT_COUNT)
    last_action = _vector("last_raw_action", last_raw_action, _JOINT_COUNT)

    pen = np.asarray(pen_6d_or_pose_xyzw, dtype=np.float64)
    if pen.shape == (7,):
        pen_features = encode_pen_pose_6d(pen)
    elif pen.shape == (_PEN_FEATURE_DIM,):
        if not np.isfinite(pen).all():
            raise ValueError("Pen features must be finite")
        pen_features = pen.astype(np.float32)
    else:
        raise ValueError("Expected 6D pen features or a 7-element xyzw pen pose")

    observation = np.concatenate(
        (
            command,
            joint_pos,
            joint_vel * np.float32(JOINT_VEL_SCALE),
            pen_features,
            last_action,
        )
    ).astype(np.float32)
    return observation
