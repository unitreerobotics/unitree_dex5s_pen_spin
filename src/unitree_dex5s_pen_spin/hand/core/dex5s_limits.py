"""Centered half-range scaling for the identified Dex5s joint limits."""

import torch

LIMIT_PARAMETERS = ("joint_lower_limit_scale", "joint_upper_limit_scale")
LIMIT_SCALE_MODE = "centered_half_range_v1"


def joint_limit_values(reference, scales):
    """Shared arithmetic for NumPy exports and Torch simulation; preserves identity exactly."""
    center = (reference[..., :1] + reference[..., 1:]) * 0.5
    # L = c - h*sL; U = c + h*sU. This form leaves scales=1 bitwise unchanged.
    return reference + (scales - 1) * (reference - center)


def scaled_joint_limits(reference, scales):
    """Scale each half-range about the original center; both zero endpoints can move."""
    if reference.shape[-1] != 2 or scales.shape[-1] != 2:
        raise ValueError("Joint limits and scales must have two endpoints")
    limits = joint_limit_values(reference, scales)
    if (
        not torch.isfinite(reference).all()
        or (reference[..., 0] >= reference[..., 1]).any()
        or not torch.isfinite(limits).all()
        or not torch.isfinite(scales).all()
        or (scales <= 0).any()
        or (limits[..., 0] >= limits[..., 1]).any()
    ):
        raise ValueError("Joint scales must be positive and produce finite lower < upper limits")
    return limits
