"""Palm-frame measurements and tracking errors. Simulator quaternions use xyzw."""

import torch
from isaaclab.envs import mdp
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_inv,
    subtract_frame_transforms,
)

from unitree_dex5s_pen_spin.backend.runtime import site_pose_w
from unitree_dex5s_pen_spin.backend.terms import SceneEntityCfg

DEFAULT_POS_BOUND_M = 0.25
PEN_SHAFT_AXIS = 0
ROBOT = SceneEntityCfg("robot")
OBJECT = SceneEntityCfg("object")


def _palm(env, cfg):
    state = env.scene[cfg.name].data
    if cfg.body_names is None:
        return state.root_link_pos_w.torch, state.root_link_quat_w.torch
    pos = state.body_link_pos_w.torch[:, cfg.body_ids]
    if pos.size(1) != 1:
        raise ValueError("Select exactly one palm body")
    return pos[:, 0], state.body_link_quat_w.torch[:, cfg.body_ids][:, 0]


def pen_pose_in_palm(env, robot_cfg=ROBOT, object_cfg=OBJECT):
    obj = env.scene[object_cfg.name].data
    relative = subtract_frame_transforms(
        *_palm(env, robot_cfg), obj.root_link_pos_w.torch, obj.root_link_quat_w.torch
    )
    return torch.cat(relative, dim=-1)


def encode_pen_features(pos, axis_dir, pos_bound_m=DEFAULT_POS_BOUND_M):
    center = torch.tanh(pos / pos_bound_m) * pos_bound_m
    return torch.cat((center, axis_dir), dim=-1)


def encode_pen_pose(pose, pos_bound_m=DEFAULT_POS_BOUND_M):
    center, rotation = pose.split((3, 4), dim=-1)
    unit = torch.zeros_like(center)
    unit[..., PEN_SHAFT_AXIS] = 1
    return encode_pen_features(center, quat_apply(rotation, unit), pos_bound_m)


def pen_pose_features_in_palm(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion"):
    bound = env.command_manager.get_term(command_name).cfg.pos_bound_m
    return encode_pen_pose(pen_pose_in_palm(env, robot_cfg, object_cfg), bound)


def points_to_palm_frame(points, *, palm_pos, palm_quat):
    delta = points - palm_pos.unsqueeze(-2)
    inverse = quat_inv(palm_quat).unsqueeze(-2).expand(*delta.shape[:-1], 4)
    return quat_apply(inverse, delta)


def link_pts_in_palm(env, link_cfg, robot_cfg=ROBOT):
    hand = env.scene[link_cfg.name]
    if link_cfg.site_names is None:
        points = hand.data.body_link_pos_w.torch[:, link_cfg.body_ids]
    else:
        points = site_pose_w(hand, link_cfg.site_ids)[..., :3]
    origin, rotation = _palm(env, robot_cfg)
    return points_to_palm_frame(points, palm_pos=origin, palm_quat=rotation).flatten(1)


def joint_pos_rel(env, asset_cfg=ROBOT, biased=False):
    offset = mdp.joint_pos_rel(env, asset_cfg)
    return offset + env.encoder_bias[:, asset_cfg.joint_ids] if biased else offset


def joint_pos_err(env, joint_cfg, command_name="motion"):
    position = env.scene[joint_cfg.name].data.joint_pos.torch
    return position[:, joint_cfg.joint_ids] - env.command_manager.get_term(command_name).joint_pos


def link_pos_err(env, link_cfg, robot_cfg=ROBOT, command_name="motion"):
    target = env.command_manager.get_term(command_name).link_pos
    return link_pts_in_palm(env, link_cfg, robot_cfg) - target.flatten(1)


def pen_pos_err(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion"):
    target = env.command_manager.get_term(command_name).object_pose
    return pen_pose_in_palm(env, robot_cfg, object_cfg)[..., :3] - target[..., :3]


def pen_axis_cosine(current_rot, target_rot):
    return (current_rot[..., PEN_SHAFT_AXIS] * target_rot[..., PEN_SHAFT_AXIS]).sum(-1)


def pen_axis_angle_err(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion"):
    pose = pen_pose_in_palm(env, robot_cfg, object_cfg)
    ref = env.command_manager.get_term(command_name).object_pose
    cosine = pen_axis_cosine(matrix_from_quat(pose[..., 3:]), matrix_from_quat(ref[..., 3:]))
    return cosine.clamp(-1, 1).acos().unsqueeze(-1)


def pen_ori_err_rad(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion"):
    return pen_axis_angle_err(env, robot_cfg, object_cfg, command_name).squeeze(-1)
