"""Tensor operations shared by simulator terms and differentiable rollouts."""

import torch


def action_rate_sq(action, previous):
    return (action - previous).square().sum(dim=-1)


def action_accel_sq(action, previous, earlier):
    return (action - 2 * previous + earlier).square().sum(dim=-1)


def gaussian_score(error, sigma):
    return torch.exp(-(error / sigma).square())


def axis_point_score(pos, axis, ref_pos, ref_axis, radius_m, sigma):
    """Measure slide and tilt at two points equidistant from the pen center."""
    displacement = pos - ref_pos
    tilt = radius_m * (axis - ref_axis)
    front = (displacement + tilt).norm(dim=-1)
    back = (displacement - tilt).norm(dim=-1)
    return gaussian_score((front + back) * 0.5, sigma)


def joint_score(error, span, sigma):
    return gaussian_score(error.abs() / span.clamp_min(1e-6), sigma).mean(dim=-1)


def mechanical_power(torque, joint_vel):
    return (torque * joint_vel).abs().sum(dim=-1)


def _load_ratio(torque, limits):
    return torque.abs() / limits.clamp_min(1e-8)


def soft_torque_excess(torque, limits, threshold=0.85):
    excess = (_load_ratio(torque, limits) - threshold).clamp_min(0)
    return (excess / (1 - threshold)).square().sum(dim=-1)


def filtered_residual(action, previous, alpha, scale, clip):
    residual = action * scale
    if clip is not None:
        residual = residual.clamp(*clip)
    return (1 - alpha) * previous + alpha * residual


def freeze_duration(minimum, maximum, progress):
    return max(minimum, round(minimum + progress * (maximum - minimum)))


def dropout_step(holding, ticks, draw, enter, max_ticks, keep):
    continuing = (ticks < max_ticks) & (draw < keep)
    return torch.where(holding, continuing, draw < enter)


def uniform_pose_noise(position, pos_range_m, rot_range_rad):
    """Sample a translation, a uniformly oriented axis and a signed angle."""
    offset = torch.empty_like(position).uniform_(*pos_range_m)
    angle = torch.empty_like(position[..., 0]).uniform_(*rot_range_rad)
    z = torch.empty_like(angle).uniform_(-1, 1)
    azimuth = torch.empty_like(angle).uniform_(-torch.pi, torch.pi)
    radius = (1 - z.square()).clamp_min(0).sqrt()
    axis = torch.stack((radius * azimuth.cos(), radius * azimuth.sin(), z), dim=-1)
    return offset, axis, angle
