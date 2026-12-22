"""Pen dimensions, inertia and reference-based episode initialization."""

import math

import torch
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_apply,
    quat_from_angle_axis,
    quat_mul,
    quat_unique,
)

from unitree_dex5s_pen_spin.backend.events import resolve_env_ids
from unitree_dex5s_pen_spin.backend.randomization import (
    notify_shapes_changed,
    selected_geoms,
    update_geom_bounds,
)
from unitree_dex5s_pen_spin.backend.runtime import shape_field
from unitree_dex5s_pen_spin.backend.terms import SceneEntityCfg

from .curriculum import curriculum_progress

PEN_SHAFT_AXIS = 0
_SHAFT = SceneEntityCfg("object", body_names=("pen",), geom_names=("shaft",), preserve_order=True)


def solid_cylinder_inertia(mass: torch.Tensor, radius: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Return a flattened body-frame inertia tensor for a shaft parallel to X."""
    mass, radius, length = (v.reshape(-1) for v in (mass, radius, length))
    axial = mass * radius.square() / 2
    transverse = mass * (3 * radius.square() + length.square()) / 12
    diagonal = torch.stack((axial, transverse, transverse), dim=-1)
    return torch.diag_embed(diagonal).reshape(-1, 1, 9)


def sample_cylinder_geometry(
    env,
    env_ids,
    diameter_range_m=(0.0145, 0.0185),
    total_length_range_m=(0.195, 0.255),
    asset_cfg=_SHAFT,
):
    for limits in (diameter_range_m, total_length_range_m):
        if len(limits) != 2 or not 0 < limits[0] <= limits[1] < math.inf:
            raise ValueError(f"Expected a positive ordered cylinder dimension range, got {limits}")

    rows = resolve_env_ids(env, env_ids)
    pen, geoms, shapes = selected_geoms(env, asset_cfg)
    bodies = torch.arange(pen.num_bodies, device=env.device)[asset_cfg.body_ids]
    if len(shapes) != 1 or len(bodies) != 1:
        raise ValueError("Cylinder geometry requires a single shaft shape and a single rigid body")

    radius = torch.empty(len(rows), device=env.device).uniform_(*diameter_range_m) * 0.5
    length = torch.empty_like(radius).uniform_(*total_length_range_m)
    scale = shape_field(env, pen, "shape_scale")
    scale[rows, shapes, :2] = torch.stack((radius, length * 0.5), dim=-1)
    update_geom_bounds(env, rows, pen, geoms, shapes)
    notify_shapes_changed(env)

    mass = pen.data.body_mass.torch[rows, bodies]
    pen.set_inertias_index(
        inertias=solid_cylinder_inertia(mass, radius, length), body_ids=bodies, env_ids=rows
    )


def _pen_offsets(position, slide_range, twist_range, off_axis_limits):
    """Draw translations and rotations in the unperturbed shaft frame."""
    count = len(position)
    slide = position.new_empty(count, 1).uniform_(*slide_range)
    twist = position.new_empty(count).uniform_(*twist_range)
    axis = torch.zeros_like(position)
    axis[:, PEN_SHAFT_AXIS] = 1
    offset = slide * axis
    rotation = quat_from_angle_axis(twist, axis)

    if any(off_axis_limits):
        draw = position.new_empty(count, 4).uniform_(-1, 1) * position.new_tensor(off_axis_limits)
        offset[:, 1:] = draw[:, :2]
        swing = torch.zeros_like(position)
        swing[:, 1:] = draw[:, 2:]
        rotation = quat_mul(quat_from_angle_axis(swing.norm(dim=-1), swing), rotation)
    return offset, rotation


def write_clip_state(
    env,
    env_ids,
    motion,
    slide_range=(0.0, 0.0),
    twist_range=(0.0, 0.0),
    write_wrist=True,
    off_axis_limits=(0.0, 0.0, 0.0, 0.0),
):
    hand, pen = env.scene["robot"], env.scene["object"]
    joint_ids, names = hand.find_joints(motion.joint_names, preserve_order=True)
    if tuple(names) != tuple(motion.joint_names):
        raise ValueError("Simulator joints do not match the motion joint order")
    wrist = motion.wrist_pose_w[env_ids]
    if write_wrist:
        hand.write_root_link_pose_to_sim_index(root_pose=wrist, env_ids=env_ids)
    hand.write_joint_state_to_sim_index(
        position=motion.joint_pos[env_ids],
        velocity=motion.joint_vel[env_ids],
        joint_ids=joint_ids,
        env_ids=env_ids,
    )

    local = motion.object_pose[env_ids]
    position, orientation = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], local[:, :3], local[:, 3:])
    offset, delta = _pen_offsets(position, slide_range, twist_range, off_axis_limits)
    pose = torch.cat(
        (position + quat_apply(orientation, offset), quat_unique(quat_mul(orientation, delta))), dim=-1
    )
    velocity = torch.cat((motion.object_linvel_w[env_ids], motion.object_angvel_w[env_ids]), dim=-1)
    pen.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    pen.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def reset_from_clip(
    env,
    env_ids,
    command_name="motion",
    pen_slide_range=(0.0, 0.0),
    pen_twist_range=(0.0, 0.0),
    curriculum_term=None,
    write_wrist=True,
    dex5s_start_library=None,
    dex5s_measured_start_fraction=0.5,
    dex5s_synthetic_start_limits=None,
    dex5s_start_curriculum_term=None,
    dex5s_start_measured_initial_fraction=None,
    off_axis_limits=(0.0, 0.0, 0.0, 0.0),
    off_axis_curriculum_term=None,
):
    rows = resolve_env_ids(env, env_ids)
    motion = env.command_manager.get_term(command_name)
    motion.prepare_reset(rows)
    if dex5s_start_library:
        if getattr(env, "dex5s_starts", None) is None:
            from ..dex5s_starts import Dex5sStarts

            env.dex5s_starts = Dex5sStarts(
                env,
                motion,
                dex5s_start_library,
                measured_fraction=dex5s_measured_start_fraction,
                synthetic_limits=dex5s_synthetic_start_limits,
                curriculum_term=dex5s_start_curriculum_term,
                initial_measured_fraction=dex5s_start_measured_initial_fraction,
            )
        rows = env.dex5s_starts.apply(env, motion, rows)
    if not len(rows):
        return

    axial = curriculum_progress(env, curriculum_term, 0.0) if curriculum_term else 1.0
    lateral = curriculum_progress(env, off_axis_curriculum_term, 0.0) if off_axis_curriculum_term else axial
    write_clip_state(
        env,
        rows,
        motion,
        slide_range=tuple(x * axial for x in pen_slide_range),
        twist_range=tuple(x * axial for x in pen_twist_range),
        write_wrist=write_wrist,
        off_axis_limits=tuple(x * lateral for x in off_axis_limits),
    )
