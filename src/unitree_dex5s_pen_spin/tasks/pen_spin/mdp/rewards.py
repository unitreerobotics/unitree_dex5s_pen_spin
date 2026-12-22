"""Tracking, motor load and contact rewards for the simulation managers."""

import mujoco
import numpy as np
import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import matrix_from_quat

from unitree_dex5s_pen_spin.backend.runtime import actuator_force, geom_size
from unitree_dex5s_pen_spin.rl.kinematics import HandKinematics

from .. import reference_contact
from ..contact_layout import HandPenContactBinding
from . import transitions
from .metrics import action_accel_l2, pen_displacement_m
from .observations import (
    OBJECT,
    PEN_SHAFT_AXIS,
    ROBOT,
    joint_pos_err,
    link_pos_err,
    pen_pose_in_palm,
)


def pen_position_reward(env, robot_cfg=ROBOT, object_cfg=OBJECT, command_name="motion", sigma=0.05):
    return transitions.gaussian_score(pen_displacement_m(env, robot_cfg, object_cfg, command_name), sigma)


def _shaft(quaternion):
    return matrix_from_quat(quaternion)[..., PEN_SHAFT_AXIS]


def pen_axis_point_tracking_reward(
    env,
    robot_cfg=ROBOT,
    object_cfg=OBJECT,
    command_name="motion",
    axis_point_radius_m=0.1,
    sigma=0.04,
):
    center, orientation = pen_pose_in_palm(env, robot_cfg, object_cfg).split((3, 4), dim=-1)
    target, rotation = env.command_manager.get_term(command_name).object_pose.split((3, 4), dim=-1)
    return transitions.axis_point_score(
        center,
        _shaft(orientation),
        target,
        _shaft(rotation),
        axis_point_radius_m,
        sigma,
    )


def joint_tracking_reward(env, joint_cfg, command_name="motion", sigma=0.1):
    limits = env.scene[joint_cfg.name].data.joint_pos_limits.torch[:, joint_cfg.joint_ids]
    span = limits[..., 1] - limits[..., 0]
    return transitions.joint_score(joint_pos_err(env, joint_cfg, command_name), span, sigma)


def link_tracking_reward(env, link_cfg, robot_cfg=ROBOT, command_name="motion", sigma=0.025):
    delta = link_pos_err(env, link_cfg, robot_cfg, command_name).unflatten(-1, (-1, 3))
    distances = delta.norm(dim=-1)
    return transitions.gaussian_score(distances, sigma).mean(-1)


def action_rate_penalty(env):
    actions = env.action_manager
    return transitions.action_rate_sq(actions.action, actions.prev_action)


def action_accel_penalty(env):
    return action_accel_l2(env)


class _MotorTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.selection = cfg.params["asset_cfg"]

    def _torque(self, env):
        return actuator_force(env)[:, self.selection.actuator_ids]

    def _limits(self, env):
        return env.actuator_force_limit[:, self.selection.actuator_ids]


def _direct_drive_limits(model, ids):
    # A motor-space torque cap only measures joint torque for unit transmissions.
    if not np.all(model.actuator_trntype[ids] == mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError("Torque reward requires joint transmissions")
    if not np.allclose(model.actuator_gear[ids], [1, 0, 0, 0, 0, 0]):
        raise ValueError("Torque reward requires unit gearing")
    low, high = model.actuator_forcerange[ids].T
    if not model.actuator_forcelimited[ids].all() or not np.allclose(low, -high):
        raise ValueError("Expected symmetric, enabled actuator force limits")
    return high


class torque_l2_penalty(_MotorTerm):
    """Normalize by nominal caps, independent of per-episode randomization."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset = env.scene[self.selection.name]
        ids = asset.indexing.ctrl_ids[self.selection.actuator_ids].cpu().numpy()
        caps = _direct_drive_limits(env.sim.mj_model, ids)
        self.nominal = torch.as_tensor(caps, dtype=torch.float32, device=env.device).clone()
        if not self.nominal.numel() or not (self.nominal.isfinite() & (self.nominal > 0)).all():
            raise ValueError("Expected finite positive torque limits")

    def __call__(self, env, asset_cfg):
        return (self._torque(env) / self.nominal).square().sum(-1)


class mechanical_power_penalty(_MotorTerm):
    def __call__(self, env, asset_cfg):
        joint_speed = env.scene[self.selection.name].data.joint_vel.torch[:, self.selection.joint_ids]
        return transitions.mechanical_power(self._torque(env), joint_speed)


class torque_limit_excess(_MotorTerm):
    def __call__(self, env, asset_cfg, threshold=0.85):
        return transitions.soft_torque_excess(self._torque(env), self._limits(env), threshold)


class self_collision_penalty(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sensor = env.scene["finger_collision"]
        names = self.sensor.primary_names
        groups = cfg.params["link_geom_groups"]
        # Pad short groups with a duplicate. A max reduction counts each link once.
        width = max(map(len, groups))
        slots = []
        for group in groups:
            ids = [names.index(name) for name in group]
            slots.append(ids + [ids[0]] * (width - len(ids)))
        self.slots = torch.tensor(slots, device=env.device)

    def group_contacts(self, found):
        return (found[:, self.slots] > 0).any(-1).float()

    def __call__(self, env, link_geom_groups):
        return self.group_contacts(self.sensor.data.found).sum(-1)


class ReferenceContactReward(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.binding = HandPenContactBinding(env.scene["hand_pen_contact"], env.device)
        self.motion = env.command_manager.get_term("motion")
        if self.motion.reference_contact_weights is None:
            raise ValueError("Missing reference contact weights")

    def _sample(self, frame):
        return self.binding.read(), self.motion.reference_contact_weights[frame]

    def __call__(self, env):
        return reference_contact.contact_score(*self._sample(self.motion.frame_ids))


class ReferenceContactAxialReward(ReferenceContactReward):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.anchors = self.motion.reference_contact_anchors
        if self.anchors is None:
            raise ValueError("Missing reference contact anchors")
        self.hand = env.scene["robot"]
        self.pen = env.scene["object"]
        self.links = [self.hand.body_names.index(name) for name in self.binding.names]

    def __call__(self, env, tolerance=0.005, sigma=0.01, min_confidence=0.5):
        frame = self.motion.frame_ids
        hand, pen = self.hand.data, self.pen.data
        return reference_contact.axial_contact_score(
            *self._sample(frame),
            self.anchors["hand_anchor"][frame],
            self.anchors["object_anchor"][frame],
            self.anchors["anchor_valid"][frame],
            hand.body_link_pos_w.torch[:, self.links],
            matrix_from_quat(hand.body_link_quat_w.torch[:, self.links]),
            pen.root_link_pos_w.torch,
            _shaft(pen.root_link_quat_w.torch),
            tolerance=tolerance,
            sigma=sigma,
            min_confidence=min_confidence,
        )


class ReferenceContactSurfaceReward(ReferenceContactAxialReward):
    """Evaluate the finite cylinder and hand patches in the FK root frame."""

    def __init__(self, cfg, env):
        anchors = env.command_manager.get_term("motion").reference_contact_anchors
        if anchors is None or "hand_normal" not in anchors:
            raise ValueError("Surface tracking requires reference hand normals")
        super().__init__(cfg, env)
        indices = self.hand.indexing
        self.fk = HandKinematics(
            env.sim.mj_model,
            indices.body_ids.tolist(),
            indices.joint_ids.tolist(),
            env.device,
            site_bodies=(),
            site_offsets=(),
        )
        self.shaft = self.pen.find_geoms("shaft")[0]

    def __call__(self, env, tolerance=0.002, sigma=0.005, normal_sigma=0.5, min_confidence=0.5):
        frame = self.motion.frame_ids
        joints = self.hand.data.joint_pos.torch
        points, rotations, _, _ = self.fk.forward(joints, torch.zeros_like(joints))
        world_to_hand = matrix_from_quat(self.hand.data.root_link_quat_w.torch).transpose(-2, -1)
        center, quat = self.pen.data.root_link_pose_w.torch.split((3, 4), dim=-1)
        delta = center - self.hand.data.root_link_pos_w.torch
        local = (world_to_hand @ delta.unsqueeze(-1)).squeeze(-1)
        orientation = world_to_hand @ matrix_from_quat(quat)
        return reference_contact.surface_contact_score(
            *self._sample(frame),
            self.anchors["hand_anchor"][frame],
            self.anchors["hand_normal"][frame],
            self.anchors["surface_valid"][frame],
            points[:, self.links],
            rotations[:, self.links],
            local,
            orientation[..., PEN_SHAFT_AXIS],
            geom_size(env, self.pen, self.shaft)[:, 0, :2],
            tolerance=tolerance,
            sigma=sigma,
            normal_sigma=normal_sigma,
            min_confidence=min_confidence,
        )
