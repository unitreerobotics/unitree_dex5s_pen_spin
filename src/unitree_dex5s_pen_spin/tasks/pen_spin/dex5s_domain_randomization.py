"""Dex5s pad geometry and contact randomization."""

import re

import mujoco
import numpy as np
import torch
import warp as wp
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg

from unitree_dex5s_pen_spin.backend.events import resolve_env_ids
from unitree_dex5s_pen_spin.backend.randomization import notify_shapes_changed
from unitree_dex5s_pen_spin.backend.runtime import shape_field
from unitree_dex5s_pen_spin.hand.physics.contact_materials import is_dex5s_pad_geom

MESH_VARIANT_SUFFIX = "_pad_mesh_"
MESH_SCALES = (0.97, 0.985, 1.0, 1.015, 1.03)


def _pad_variant_label(name, index, names):
    direct = name + MESH_VARIANT_SUFFIX + str(index)
    if direct in names:
        return direct
    suffix = re.search(r"(_[0-9]+)$", name)
    if suffix:
        stem = name[: -len(suffix.group(1))]
        for candidate in (
            stem + MESH_VARIANT_SUFFIX + str(index) + suffix.group(1),
            stem + MESH_VARIANT_SUFFIX + str(index),
        ):
            if candidate in names:
                return candidate
    raise ValueError(f"Missing Dex5s pad mesh variant {index} for {name}")


@configclass
class Dex5sMeshBankSolverCfg(MJWarpSolverCfg):
    skip_visual_only_geoms: bool = False


def add_pad_mesh_variants(stage, source):
    """Bake interchangeable pad meshes into MJWarp's shared mesh bank."""
    from pxr import Gf, UsdGeom

    if not is_dex5s_pad_geom(source.GetName()):
        return
    mesh = UsdGeom.Mesh(source)
    points = mesh.GetPointsAttr().Get()
    for i, scale in enumerate(MESH_SCALES):
        if scale == 1.0:
            continue
        dst = UsdGeom.Mesh.Define(stage, str(source.GetPath()) + MESH_VARIANT_SUFFIX + str(i))
        dst.CreatePointsAttr([Gf.Vec3f(point * scale) for point in points])
        dst.CreateFaceVertexCountsAttr(mesh.GetFaceVertexCountsAttr().Get())
        dst.CreateFaceVertexIndicesAttr(mesh.GetFaceVertexIndicesAttr().Get())
        dst.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        dst.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        dst.CreateDisplayOpacityAttr([0.0])
        # The ten pad meshes in the native USD have no authored local xform.
        if mesh.GetOrderedXformOps():
            dst.MakeMatrixXform().Set(mesh.GetLocalTransformation())


def randomize_contact_solver(env, ids, hand, collision):
    """Apply independent contact draws for palm/thumb and four fingers."""
    model = env._physics_bridge.solver.mj_model
    generator = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed) + 553)
    shape = shape_field(env, hand, "mujoco.solref").shape[1]
    palm_thumb = torch.zeros(shape, device=env.device, dtype=torch.bool)
    geom_ids = hand.indexing.geom_ids.cpu().tolist()
    selection = ["palm_link" in model.geom(g).name or "/right_thumb_" in model.geom(g).name for g in geom_ids]
    palm_thumb[hand.indexing.shape_ids] = torch.tensor(selection, device=env.device)
    solref = shape_field(env, hand, "mujoco.solref")
    solimp = shape_field(env, hand, "mujoco.geom_solimp")
    scales = []
    for group, width in ((palm_thumb, (2.0, 5.0)), (~palm_thumb, (1.0, 2.0))):
        cols = (collision & group).nonzero().flatten()
        for field, axis, bounds in (
            (solref, 0, (1.0, 2.0)),
            (solref, 1, (0.8, 1.2)),
            (solimp, 2, width),
            (solimp, 0, (0.5, 1.0)),
        ):
            lo, hi = bounds
            draw = torch.rand((len(ids), 1), device=env.device, generator=generator)
            factor = lo + (hi - lo) * draw
            field[ids[:, None], cols, axis] *= factor
            scales.append(factor)
    target_scales = torch.cat(scales, dim=-1)
    if env.cfg.dex5s_wm_contact_context:
        env.dex5s_solver_context = target_scales


def randomize_hand_physics(env, env_ids):
    """Scale identified armature, link mass and inertia and select per-world pad geometry."""
    hand = env.scene["robot"]
    ids = resolve_env_ids(env, env_ids)
    generator = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed) + 554)

    def scale(values, low, high):
        return values * (
            low + (high - low) * torch.rand(values.shape, device=env.device, generator=generator)
        )

    old_armature = hand.data.joint_armature.torch[ids].clone()
    new_armature = scale(old_armature, 0.75, 1.3)
    hand.write_joint_armature_to_sim_index(armature=new_armature, env_ids=ids)
    hand.set_masses_index(masses=scale(hand.data.body_mass.torch[ids], 0.4, 1.5), env_ids=ids)
    # A shared multiplier for the three principal moments preserves valid inertias.
    inertia = (
        hand.data.body_inertia.torch[ids].flatten(-2)
        if hand.data.body_inertia.torch.ndim == 4
        else hand.data.body_inertia.torch[ids]
    )
    hand.set_inertias_index(
        inertias=inertia * scale(torch.ones_like(inertia[..., :1]), 0.4, 1.5), env_ids=ids
    )

    bridge = env._physics_bridge
    solver = bridge.solver
    model = solver.mj_model
    labels = env.sim.backend_manager.get_model().shape_label
    shape_ids = solver.mjc_geom_to_newton_shape.numpy()[0]
    names = {labels[shape]: g for g, shape in enumerate(shape_ids) if shape >= 0}
    pad_names = [
        name for name in names if "/robot/" in name and "/Collisions/" in name and is_dex5s_pad_geom(name)
    ]
    pads = [names[name] for name in pad_names]
    if len(pads) != 10:
        raise ValueError(f"Expected 10 Dex5s finger pad meshes, got {len(pads)}")
    lookup = np.array(
        [
            [names[_pad_variant_label(name, i, names)] if factor != 1 else names[name] for name in pad_names]
            for i, factor in enumerate(MESH_SCALES)
        ]
    )
    if np.any(model.geom_type[lookup] != mujoco.mjtGeom.mjGEOM_MESH) or np.any(model.geom_dataid[lookup] < 0):
        raise ValueError("Dex5s pad variants were not compiled as meshes")
    variants = np.setdiff1d(lookup, pads)
    if np.any(model.geom_contype[variants] | model.geom_conaffinity[variants]):
        raise ValueError("Mesh bank variants must not create separate contacts")
    bucket = torch.randint(len(MESH_SCALES), (len(ids),), device=env.device, generator=generator)
    env.dex5s_pad_buckets = bucket
    env.dex5s_pad_mesh_bank = (np.array(pads), lookup)
    chosen = torch.as_tensor(lookup, device=env.device)[bucket]
    pad_ids = torch.as_tensor(pads, device=env.device)
    runtime = solver.mjw_model
    dataid = wp.to_torch(runtime.geom_dataid).expand(env.num_envs, -1).clone()
    dataid[ids[:, None], pad_ids] = torch.as_tensor(model.geom_dataid, device=env.device)[chosen]
    runtime.geom_dataid = wp.from_torch(dataid, dtype=runtime.geom_dataid.dtype)
    bridge.dex5s_pad_dataid = dataid  # Keep storage alive for CUDA graphs.

    # Mesh frames and broadphase bounds are compiled for each bank entry.
    bounds = torch.as_tensor(model.geom_aabb, device=env.device, dtype=torch.float32)[chosen]
    aabb = wp.to_torch(runtime.geom_aabb)
    if aabb.shape[0] != env.num_envs:
        aabb = aabb.expand(env.num_envs, *aabb.shape[1:]).clone()
        bridge._batched_aabb = aabb
        runtime.geom_aabb = wp.from_torch(aabb, dtype=runtime.geom_aabb.dtype)
    aabb[ids[:, None], pad_ids] = bounds.reshape(len(ids), len(pads), 2, 3)
    wp.to_torch(runtime.geom_rbound)[ids[:, None], pad_ids] = torch.as_tensor(
        model.geom_rbound, device=env.device, dtype=torch.float32
    )[chosen]
    solver._invalidate_contact_fast_path()
    env.sim.backend_manager._invalidate_graph()
    notify_shapes_changed(env)
