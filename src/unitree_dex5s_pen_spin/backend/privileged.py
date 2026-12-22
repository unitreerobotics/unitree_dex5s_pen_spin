"""Dimensionless dynamics features consumed by the world model."""

import torch

from .runtime import geom_size, nominal, shape_field
from .terms import SceneEntityCfg

_HAND = SceneEntityCfg("robot")
_PEN = SceneEntityCfg("object")

DR_PARAM_NAMES = (
    "friction_ratio",
    "object_mass_ratio",
    "kp_ratio",
    "kd_ratio",
    "joint_damping_ratio",
    "object_size_ratio",
)


def _ratio(current, base):
    return (current / base.clamp_min(1e-8)).flatten(1).mean(dim=1)


def _drive_ratios(env, hand, cfg):
    """Compare gains and viscous friction in the canonical hand joint order."""
    drives, joints = cfg.actuator_ids, cfg.joint_ids
    index = hand.indexing
    ctrl_ids = index.ctrl_ids[drives]
    kp = _ratio(hand.data.joint_stiffness.torch[:, drives], nominal(env, "actuator_gainprm", ctrl_ids)[:, 0])
    kd = _ratio(hand.data.joint_damping.torch[:, drives], -nominal(env, "actuator_biasprm", ctrl_ids)[:, 2])

    friction = hand.data.joint_viscous_friction_coeff.torch[:, joints]
    return kp, kd, _ratio(friction, nominal(env, "dof_damping", index.joint_v_adr[joints]))


def dr_params_privileged(
    env,
    robot_cfg: SceneEntityCfg = _HAND,
    object_cfg: SceneEntityCfg = _PEN,
) -> torch.Tensor:
    if env.scene.device == "meta":
        return torch.ones((env.num_envs, len(DR_PARAM_NAMES)), device=env.device)

    hand, pen = env.scene[robot_cfg.name], env.scene[object_cfg.name]
    shapes = hand.indexing.shape_ids[robot_cfg.geom_ids]
    geoms = hand.indexing.geom_ids[robot_cfg.geom_ids]
    mapped = shapes >= 0
    sliding = shape_field(env, hand, "shape_material_mu")[:, shapes[mapped]]
    friction = _ratio(sliding, nominal(env, "geom_friction", geoms[mapped])[:, 0])

    bodies = object_cfg.body_ids
    mass = _ratio(
        pen.data.body_mass.torch[:, bodies], nominal(env, "body_mass", pen.indexing.body_ids[bodies])
    )
    pen_geoms = object_cfg.geom_ids
    size = _ratio(geom_size(env, pen, pen_geoms), nominal(env, "geom_size", pen.indexing.geom_ids[pen_geoms]))
    return torch.stack((friction, mass, *_drive_ratios(env, hand, robot_cfg), size), dim=-1)
