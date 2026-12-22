"""Tracking thresholds and simulator health checks."""

import math

from unitree_dex5s_pen_spin.backend.events import NanGuard

from .metrics import pen_displacement_m
from .observations import OBJECT, ROBOT, pen_ori_err_rad


def pen_pos_out_of_bounds(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion", threshold=0.055):
    return pen_displacement_m(env, robot_cfg, object_cfg, command_name) > threshold


def pen_tilt_out_of_bounds(
    env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion", threshold_deg=65.0
):
    return pen_ori_err_rad(env, robot_cfg, object_cfg, command_name) >= math.radians(threshold_deg)


def clip_completed(env, command_name="motion"):
    clip = env.command_manager.get_term(command_name)
    return clip.time_steps >= clip.trajectory_lengths - 1


def invalid_sim_state(env, object_cfg=OBJECT, max_pos=2.5, max_vel=75.0):
    state = env.scene[object_cfg.name].data
    local = state.root_link_pos_w.torch - env.scene.env_origins
    return (
        NanGuard.detect_nans(env.sim.data)
        | (local.abs() > max_pos).any(-1)
        | (state.root_link_lin_vel_w.torch.abs() > max_vel).any(-1)
        | (env.scene["robot"].data.joint_vel.torch.abs() > max_vel).any(-1)
    )
