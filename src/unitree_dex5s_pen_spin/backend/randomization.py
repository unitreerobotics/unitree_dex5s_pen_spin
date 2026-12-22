"""Domain randomization that Isaac Lab's events do not cover, written through the Newton model.

Newton's material event samples one friction coefficient and no MJCF contact solver
parameters, and nothing resizes individual primitives. Effort caps and inertia
stretches use native asset setters. Nominal values come from the compiled MJCF.
"""

import torch
from isaaclab.utils.math import sample_log_uniform, sample_uniform
from newton import ModelFlags

from unitree_dex5s_pen_spin.backend.runtime import shape_field

from .events import resolve_env_ids
from .terms import SceneEntityCfg

FRICTION_FIELDS = ("shape_material_mu", "shape_material_mu_torsional", "shape_material_mu_rolling")
# Newton reads shape solref as raw MuJoCo values only in this mode (SOLREF_MODE_RAW).
RAW_SOLREF = 1


def _sample(shape, bounds, device, distribution="uniform"):
    lo, hi = map(float, bounds)
    lower = torch.tensor(lo, device=device)
    upper = torch.tensor(hi, device=device)
    if distribution == "uniform":
        return sample_uniform(lower, upper, shape, device)
    if distribution == "log_uniform":
        if lo <= 0:
            raise ValueError("log_uniform requires positive bounds")
        return sample_log_uniform(lower, upper, shape, device)
    raise ValueError(distribution)


def selected_geoms(env, asset_cfg):
    """The asset, its canonical MJCF geom ids and their shape columns in Newton's view."""
    asset = env.scene[asset_cfg.name]
    geoms = asset.indexing.geom_ids[asset_cfg.geom_ids].long()
    shapes = asset.indexing.shape_ids[asset_cfg.geom_ids].long()
    if (shapes < 0).any():
        raise ValueError(f"{asset_cfg.name}: selected geoms have no Newton shape")
    return asset, geoms, shapes


def notify_shapes_changed(env):
    env.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def update_geom_bounds(env, env_ids, asset, geoms, shapes):
    """Refresh the broadphase bounds of resized primitives, which MuJoCo only computes at compile."""
    import mujoco

    size = shape_field(env, asset, "shape_scale")[env_ids[:, None], shapes]
    kinds = torch.as_tensor(env.sim.mj_model.geom_type[geoms.cpu().numpy()].copy(), device=env.device)[
        None, :, None
    ]
    radius, half_length = size[..., :1], size[..., 1:2]
    sphere = kinds == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    capsule = kinds == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    cylinder = kinds == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    box = kinds == int(mujoco.mjtGeom.mjGEOM_BOX)
    if not (sphere | capsule | cylinder | box).all():
        raise ValueError("Only sphere, capsule, cylinder and box geoms can be resized")
    half = size.clone()
    half = torch.where(sphere, radius.expand_as(size), half)
    half = torch.where(capsule, torch.cat((radius, radius, radius + half_length), -1), half)
    half = torch.where(cylinder, torch.cat((radius, radius, half_length), -1), half)
    bound = torch.where(sphere, radius, size.norm(dim=-1, keepdim=True))
    bound = torch.where(capsule, radius + half_length, bound)
    bound = torch.where(cylinder, torch.cat((radius, half_length), -1).norm(dim=-1, keepdim=True), bound)
    env._physics_bridge.write_geom_bounds(env_ids, geoms, bound.squeeze(-1), half)


def encoder_bias(env, env_ids, bias_range, asset_cfg=SceneEntityCfg("robot")):
    ids = resolve_env_ids(env, env_ids)
    joints = torch.arange(env.scene[asset_cfg.name].num_joints, device=env.device)[asset_cfg.joint_ids]
    env.encoder_bias[ids[:, None], joints] = _sample((len(ids), len(joints)), bias_range, env.device)
