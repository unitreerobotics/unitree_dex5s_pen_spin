"""Residual action scaling, clipping, and exponential smoothing."""

from __future__ import annotations

import numpy as np

from .config import ACTION_ALPHA, ACTION_SCALE, DEX5S_JOINT_ORDER, RESIDUAL_CLIP

_JOINT_COUNT = len(DEX5S_JOINT_ORDER)


class ResidualActionFilter:
    """Match the trainer's filtered residual: scale, clip, then EMA toward the target."""

    def __init__(self, scale=ACTION_SCALE, clip=RESIDUAL_CLIP, alpha=ACTION_ALPHA):
        self.scale = float(scale)
        self.clip = None if clip is None else (float(clip[0]), float(clip[1]))
        self.alpha = float(alpha)
        if not np.isfinite(self.scale) or not np.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("scale must be finite and alpha must be in [0, 1]")
        if self.clip is not None and not self.clip[0] < self.clip[1]:
            raise ValueError("clip bounds must be ordered lower < upper")
        self.processed = np.zeros(_JOINT_COUNT, dtype=np.float32)

    def reset(self):
        """Clear the EMA state at run start or episode reset."""
        self.processed = np.zeros(_JOINT_COUNT, dtype=np.float32)

    def step(self, raw_action, reference_joint_pos):
        """Return ``(processed_residual, target_joint_pos)`` for one control tick."""
        raw = np.asarray(raw_action, dtype=np.float32)
        reference = np.asarray(reference_joint_pos, dtype=np.float32)
        if raw.shape != (_JOINT_COUNT,) or reference.shape != (_JOINT_COUNT,):
            raise ValueError(
                f"Expected {_JOINT_COUNT}-element raw action and reference joint position"
            )
        if not np.isfinite(raw).all() or not np.isfinite(reference).all():
            raise ValueError("Raw action and reference joint position must be finite")

        residual = raw * np.float32(self.scale)
        if self.clip is not None:
            residual = np.clip(residual, np.float32(self.clip[0]), np.float32(self.clip[1]))
        processed = (
            (np.float32(1.0 - self.alpha)) * self.processed
            + np.float32(self.alpha) * residual
        ).astype(np.float32)
        target = (reference + processed).astype(np.float32)
        if not np.isfinite(processed).all() or not np.isfinite(target).all():
            raise ValueError("Filtered residual and target joint position must be finite")
        self.processed = processed
        return processed, target
