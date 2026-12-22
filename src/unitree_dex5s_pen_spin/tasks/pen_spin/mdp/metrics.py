"""Per-environment diagnostics, before aggregation by the metrics manager."""

import torch

from unitree_dex5s_pen_spin.backend.runtime import actuator_force

from .observations import OBJECT, ROBOT, pen_ori_err_rad, pen_pos_err
from .transitions import action_accel_sq


def pen_displacement_m(env, robot_cfg, object_cfg, command_name):
    return pen_pos_err(env, robot_cfg, object_cfg, command_name).norm(dim=-1)


def pen_pos_err_cm(env, command_name="motion", robot_cfg=ROBOT):
    return 100 * pen_displacement_m(env, robot_cfg, OBJECT, command_name)


def pen_tilt_err_deg(env, command_name="motion", robot_cfg=ROBOT):
    return torch.rad2deg(pen_ori_err_rad(env, robot_cfg, OBJECT, command_name))


def finger_speed_rms(env, joint_cfg):
    velocity = env.scene[joint_cfg.name].data.joint_vel.torch
    return velocity[:, joint_cfg.joint_ids].square().mean(-1).sqrt()


def finger_accel_rms(env, joint_cfg):
    acceleration = env.scene[joint_cfg.name].data.joint_acc.torch
    return acceleration[:, joint_cfg.joint_ids].square().mean(-1).sqrt()


def torque_sat_ratio(env, asset_cfg):
    ids = asset_cfg.actuator_ids
    near_cap = actuator_force(env)[:, ids].abs() >= env.actuator_force_limit[:, ids] * 0.98
    return near_cap.float().mean(-1)


def action_accel_l2(env):
    manager = env.action_manager
    return action_accel_sq(manager.action, manager.prev_action, env.prev_prev_action)
