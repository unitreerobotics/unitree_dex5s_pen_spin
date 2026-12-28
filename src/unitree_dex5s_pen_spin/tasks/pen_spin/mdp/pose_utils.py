"""Validation for fixed wrist transforms."""

import torch


def normalize_mount_pose(
    pose, *, device=None, dtype=torch.float32, label: str = "wrist pose"
) -> torch.Tensor:
    transform = torch.as_tensor(pose, dtype=dtype, device=device)
    if transform.shape != (7,) or not transform.isfinite().all():
        raise ValueError(f"{label} requires seven finite values")
    origin, orientation = transform.split((3, 4))
    length = orientation.norm()
    if not 0 < length < float("inf"):
        raise ValueError(f"{label} needs a nonzero finite quaternion")
    return torch.cat((origin, orientation / length))
