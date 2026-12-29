"""Batched 3D rotations acting on column vectors, with quaternions in wxyz order."""

from __future__ import annotations

import torch
import torch.nn.functional as F


# Explicit reductions let torch.compile fuse these small products and avoid TF32.
def mm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Multiply matrices, broadcasting their leading dimensions."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(dim=-2)


def mv(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply each matrix to a vector, broadcasting their leading dimensions."""
    return (A * x.unsqueeze(-2)).sum(dim=-1)


def skew(v: torch.Tensor) -> torch.Tensor:
    """Return the matrix representing the cross product with v on the left."""
    x, y, z = v.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Normalize each quaternion and convert it to a rotation matrix."""
    w, x, y, z = F.normalize(q, dim=-1).unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, zx = x * y, y * z, z * x
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1 - 2 * (yy + zz),
            2 * (xy - wz),
            2 * (zx + wy),
            2 * (xy + wz),
            1 - 2 * (xx + zz),
            2 * (yz - wx),
            2 * (zx - wy),
            2 * (yz + wx),
            1 - 2 * (xx + yy),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def _canonical(q: torch.Tensor) -> torch.Tensor:
    return torch.where(q[..., :1] < 0, -q, q)


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Recover a unit quaternion with nonnegative scalar part, including at half turns."""
    dtype = m.dtype
    if dtype == torch.float16:
        m = m.float()
    m00, m01, m02 = m[..., 0, :].unbind(-1)
    m10, m11, m12 = m[..., 1, :].unbind(-1)
    m20, m21, m22 = m[..., 2, :].unbind(-1)
    # The diagonal determines the absolute values. Use the largest as the
    # positive pivot so the remaining three divisions stay well conditioned.
    squares = torch.stack(
        (1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22),
        dim=-1,
    )
    magnitudes = 0.5 * squares.clamp_min(1e-10).sqrt()
    pivot, index = magnitudes.max(dim=-1)
    divisor = 4 * pivot
    xw, yw, zw = (m21 - m12) / divisor, (m02 - m20) / divisor, (m10 - m01) / divisor
    xy, yz, zx = (m01 + m10) / divisor, (m12 + m21) / divisor, (m20 + m02) / divisor
    candidates = torch.stack(
        (
            torch.stack((pivot, xw, yw, zw), dim=-1),
            torch.stack((xw, pivot, xy, zx), dim=-1),
            torch.stack((yw, xy, pivot, yz), dim=-1),
            torch.stack((zw, zx, yz, pivot), dim=-1),
        ),
        dim=-2,
    )
    row = index[..., None, None].expand_as(candidates[..., :1, :])
    q = candidates.gather(-2, row).squeeze(-2)
    return _canonical(F.normalize(q, dim=-1)).to(dtype)


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Apply Rodrigues' formula to unit axes and angles in radians."""
    identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
    projection = axis.unsqueeze(-1) * axis.unsqueeze(-2)
    theta = angle[..., None, None]
    cosine = theta.cos()
    return cosine * identity + (1 - cosine) * projection + theta.sin() * skew(axis)


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    """Map rotation vectors to matrices, using Taylor coefficients near zero."""
    # The small-angle threshold and denominator guard underflow in float16.
    dtype = v.dtype
    if dtype == torch.float16:
        v = v.float()
    squared = v.square().sum(dim=-1)[..., None, None]
    small = squared < 1e-8
    theta = (squared + 1e-12).sqrt()
    a = torch.where(small, 1 - squared / 6, theta.sin() / theta)
    b = torch.where(small, 0.5 - squared / 24, (1 - theta.cos()) / (squared + 1e-12))
    K = skew(v)
    identity = torch.eye(3, dtype=v.dtype, device=v.device)
    return (identity + a * K + b * mm(K, K)).to(dtype)


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    """Return the shortest rotation vector for a quaternion."""
    dtype = q.dtype
    if dtype == torch.float16:
        q = q.float()
    q = _canonical(q)
    w, vector = q[..., :1], q[..., 1:]
    s = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    small = s < 1e-6
    # Keep atan2 differentiable even in the unused branch for a zero quaternion.
    safe_w = w.clamp_min(1e-6)
    half_angle = torch.atan2(s, torch.where(small, safe_w, w))
    scale = torch.where(small, 2 / safe_w, 2 * half_angle / (s + 1e-12))
    return (vector * scale).to(dtype)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Map rotation matrices to principal rotation vectors in radians."""
    return quat_to_rotvec(mat_to_quat(R))


def angle_error(r, goal):
    """Return the angular distance between rotations in radians."""
    relative = mm(r, goal.transpose(-1, -2))
    antisymmetric = (relative - relative.transpose(-1, -2)) * 0.5
    axial = torch.stack(
        (antisymmetric[..., 2, 1], antisymmetric[..., 0, 2], antisymmetric[..., 1, 0]), dim=-1
    )
    sine = torch.linalg.vector_norm(axial, dim=-1)
    trace = relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cosine = ((trace - 1) * 0.5).clamp(-1, 1)
    return torch.atan2(sine, cosine)
