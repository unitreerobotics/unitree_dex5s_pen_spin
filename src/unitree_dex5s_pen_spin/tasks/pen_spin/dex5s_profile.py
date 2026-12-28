"""Dex5s USD, ground contacts and randomized hand dynamics."""

from dataclasses import fields
from functools import partial
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import warp as wp
from isaaclab.managers import (
    EventTermCfg,
    ManagerTermBase,
    TerminationTermCfg,
)
from mujoco_warp._src.types import ContactType

from unitree_dex5s_pen_spin.backend.conversion import build_env_cfg
from unitree_dex5s_pen_spin.backend.env import DexManagerBasedRLEnv
from unitree_dex5s_pen_spin.backend.events import resolve_env_ids
from unitree_dex5s_pen_spin.backend.randomization import (
    RAW_SOLREF,
    _sample,
    notify_shapes_changed,
)
from unitree_dex5s_pen_spin.backend.runtime import (
    CanonicalData,
    PhysicsBridge,
    shape_field,
)
from unitree_dex5s_pen_spin.backend.terms import MetricsTermCfg
from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S

from .config.constants import (
    TRACKING_JOINT_NAMES,
    TRACKING_LINK_SITE_NAMES,
    TRACKING_PALM_BODY_NAME,
)
from .mdp.commands import finite_diff

DEX5S_CONTACT_CONDIM = 6
DEX5S_TORSIONAL_FRICTION = 0.005
DEX5S_ROLLING_FRICTION = 0.0001
DEX5S_ROTATIONAL_FRICTION_SCALE_RANGE = (0.5, 2.0)
DEX5S_METAL_CONTACT_TIMECONST = 0.003
DEX5S_SILICONE_CONTACT_TIMECONST = 0.010
DEX5S_PEN_CONTACT_TIMECONST = 0.010
DEX5S_METAL_CONTACT_DAMPING_RATIO = 1.0
DEX5S_CONTACT_DAMPING_RATIO = 1.5
DEX5S_MAX_DROP_BELOW_PALM_M = 0.07  # The threshold is about 25 mm above the table at the fixed hand height.
FLIPPED_JOINTS = frozenset(
    ("right_thumb_pitch_joint", "right_little_finger_pitch_joint", "right_little_finger_roll1_joint")
)


def _spawn_dex5s_with_condim(
    spawn_fn, prim_path, cfg, translation=None, orientation=None, *, mesh_variants=False, **kwargs
):
    import isaaclab.sim as sim_utils
    from pxr import Sdf, Usd, UsdPhysics

    prim = spawn_fn(prim_path, cfg, translation, orientation, **kwargs)
    stage = prim.GetStage()
    for path in sim_utils.find_matching_prim_paths(prim_path):
        for shape in list(Usd.PrimRange(stage.GetPrimAtPath(path))):
            if shape.HasAPI(UsdPhysics.CollisionAPI):
                shape.CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int, custom=False).Set(
                    DEX5S_CONTACT_CONDIM
                )
                if mesh_variants:
                    from .dex5s_domain_randomization import add_pad_mesh_variants

                    add_pad_mesh_variants(stage, shape)
    return prim


def dex5s_robot(motion, *, mesh_variants=False):
    from unitree_dex5s_pen_spin.hand.assets.robots.dex5s import get_dex5s_hand_cfg
    from unitree_dex5s_pen_spin.hand.parameters import HandDynamicsCfg
    from unitree_dex5s_pen_spin.hand.sysid import (
        apply_identified_snapshot,
    )

    dynamics = HandDynamicsCfg()
    pos = motion.fixed_wrist_pose_w[:3]
    x, y, z, w = motion.fixed_wrist_pose_w[3:]
    robot = get_dex5s_hand_cfg(
        usd_path=PRODUCTION_DEX5S.usd_path,
        prim_path="{ENV_REGEX_NS}/robot",
        init_pos=pos,
        init_rot=(w, x, y, z),
        joint_friction=dynamics.friction_model,
        friction_transition_speed=dynamics.friction_transition_speed,
    )
    robot.spawn.func = partial(_spawn_dex5s_with_condim, robot.spawn.func, mesh_variants=mesh_variants)
    robot.joint_ordering = list(TRACKING_JOINT_NAMES)
    apply_identified_snapshot(robot, dynamics)
    return robot


def configure_dex5s_dynamics(task, motion):
    pos = motion.fixed_wrist_pose_w[:3]
    task.camera.lookat = (pos[0], pos[1], pos[2] * 0.7)
    task.events["reset_pen_state"].params["write_wrist"] = False
    task.events["dex5s_contact"] = EventTermCfg(func=apply_contact_materials, mode="startup")
    if not motion.evaluation:
        task.events["dex5s_drive"] = EventTermCfg(func=randomize_drive, mode="reset")


def configure_drop_terms(task, drop_steps, drop_below_palm_m):
    task.metrics["pen_ground_contact"] = MetricsTermCfg(func=pen_ground_contact, per_substep=True)
    task.terminations["dropped"] = TerminationTermCfg(
        func=Dex5sDropped,
        params={
            "ground_contact_drop_steps": drop_steps,
            "drop_below_palm_m": min(drop_below_palm_m, DEX5S_MAX_DROP_BELOW_PALM_M),
        },
    )


def build_hand_env_cfg(task, robot, env_type, *, mesh_variants=False, **kwargs):
    from isaaclab.sim import RigidBodyMaterialBaseCfg

    from unitree_dex5s_pen_spin.hand.sim.backend import newton_physics_cfg

    physics = newton_physics_cfg({"tolerance": 1e-4, "njmax": 512}, num_substeps=1)
    if mesh_variants:
        from .dex5s_domain_randomization import Dex5sMeshBankSolverCfg

        solver = physics.solver_cfg
        physics.solver_cfg = Dex5sMeshBankSolverCfg(
            **{f.name: getattr(solver, f.name) for f in fields(solver)}
        )
    physics.load_visual_shapes = True
    cfg = build_env_cfg(task, native_robot=robot, physics=physics, **kwargs)
    cfg.class_type = env_type
    cfg.sim.physics_material = RigidBodyMaterialBaseCfg(
        static_friction=1.0, dynamic_friction=1.0, restitution=0.0
    )
    return cfg


@wp.kernel
def _flag_pen_ground_contacts(
    geoms: wp.array(dtype=wp.vec2i),
    worlds: wp.array(dtype=int),
    types: wp.array(dtype=int),
    count: wp.array(dtype=int),
    kinds: wp.array(dtype=int),
    workers: int,
    constraint_flag: int,
    found: wp.array(dtype=float),
):
    for i in range(wp.tid(), wp.min(count[0], geoms.shape[0]), workers):
        if (types[i] & constraint_flag) != 0:
            pair = geoms[i]
            if pair[0] >= 0 and pair[1] >= 0:
                a, b = kinds[pair[0]], kinds[pair[1]]
                if (a == 1 and b == 2) or (a == 2 and b == 1):
                    wp.atomic_max(found, worlds[i], 1.0)


def pen_ground_contact(env):
    """Report pen-ground constraints per physics substep."""
    bridge = env._physics_bridge
    data = bridge.solver.mjw_data
    contact = data.contact
    found = bridge.pen_ground_found.zero_()
    workers = min(env.num_envs * 16, contact.geom.shape[0])
    wp.launch(
        _flag_pen_ground_contacts,
        dim=workers,
        inputs=[
            contact.geom,
            contact.worldid,
            contact.type,
            data.nacon,
            bridge.pen_ground_kinds,
            workers,
            int(ContactType.CONSTRAINT),
            bridge.pen_ground_found_wp,
        ],
        stream=wp.stream_from_torch(torch.device(env.device)),
    )
    return found


class Dex5sDropped(ManagerTermBase):
    """Detect sustained ground contact or a drop below the palm."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.contact_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

    def reset(self, env_ids=None):
        self.contact_steps[resolve_env_ids(self._env, env_ids)] = 0

    def __call__(self, env, ground_contact_drop_steps, drop_below_palm_m):
        touching = env.metrics_manager.substeps["pen_ground_contact"] > 0
        self.contact_steps.add_(1).masked_fill_(~touching, 0)
        return dropped(env, drop_below_palm_m) | (self.contact_steps >= ground_contact_drop_steps)


def _shape_collision_mask(env, asset):
    from newton import ShapeFlags

    return (shape_field(env, asset, "shape_flags")[0] & int(ShapeFlags.COLLIDE_SHAPES)) != 0


def apply_contact_materials(
    env,
    env_ids,
    low_torsion_fraction=0.0,
    low_torsion_range=(0.0001, 0.0006),
    silicone_sliding_friction=None,
    metal_sliding_friction=None,
    randomize_contacts=False,
):
    from unitree_dex5s_pen_spin.hand.parameters import RandomizationContactCfg
    from unitree_dex5s_pen_spin.hand.physics.contact_materials import (
        apply_pair_materials,
        sync_split_hand_shape_values,
    )

    evaluation = env.command_manager.get_term("motion").cfg.evaluation
    hand, obj = env.scene["robot"], env.scene["object"]
    sliding = RandomizationContactCfg()
    if silicone_sliding_friction is not None:
        lo, sliding.elastomer_nominal, hi = silicone_sliding_friction
        sliding.elastomer_range = (lo, hi)
    if metal_sliding_friction is not None:
        lo, sliding.metal_nominal, hi = metal_sliding_friction
        sliding.metal_range = (lo, hi)
    silicone, mu_elastomer, mu_metal = apply_pair_materials(
        hand, (obj,), env.sim, sliding, randomize=not evaluation
    )
    if env.cfg.dex5s_wm_contact_context:
        env.dex5s_sliding_context = torch.stack((mu_elastomer, mu_metal), dim=-1)

    ids = resolve_env_ids(env, env_ids)
    collision = _shape_collision_mask(env, hand)
    obj_collision = _shape_collision_mask(env, obj)
    solref = shape_field(env, hand, "mujoco.solref")
    timeconst = torch.where(silicone, DEX5S_SILICONE_CONTACT_TIMECONST, DEX5S_METAL_CONTACT_TIMECONST)
    solref[ids, :, 0] = torch.where(collision, timeconst, solref[ids, :, 0])
    damping = torch.where(silicone, DEX5S_CONTACT_DAMPING_RATIO, DEX5S_METAL_CONTACT_DAMPING_RATIO)
    solref[ids, :, 1] = torch.where(collision, damping, solref[ids, :, 1])
    mode = shape_field(env, hand, "mujoco.solref_mode")
    mode[ids] = torch.where(collision, RAW_SOLREF, mode[ids])
    solimp = shape_field(env, hand, "mujoco.geom_solimp")
    metal_solimp = torch.tensor((0.95, 0.99, 0.0001), device=env.device, dtype=solimp.dtype)
    silicone_solimp = torch.tensor((0.9, 0.95, 0.001), device=env.device, dtype=solimp.dtype)
    surface_solimp = torch.where(silicone[:, None], silicone_solimp, metal_solimp)
    solimp[ids, :, :3] = torch.where(collision[:, None], surface_solimp, solimp[ids, :, :3])
    obj_solref = shape_field(env, obj, "mujoco.solref")
    obj_solref[ids, :, 0] = torch.where(obj_collision, DEX5S_PEN_CONTACT_TIMECONST, obj_solref[ids, :, 0])
    obj_solref[ids, :, 1] = torch.where(obj_collision, DEX5S_CONTACT_DAMPING_RATIO, obj_solref[ids, :, 1])
    obj_mode = shape_field(env, obj, "mujoco.solref_mode")
    obj_mode[ids] = torch.where(obj_collision, RAW_SOLREF, obj_mode[ids])
    obj_solimp = shape_field(env, obj, "mujoco.geom_solimp")
    obj_solimp[ids, :, :3] = torch.where(obj_collision[:, None], silicone_solimp, obj_solimp[ids, :, :3])

    for field, nominal in (
        ("shape_material_mu_torsional", DEX5S_TORSIONAL_FRICTION),
        ("shape_material_mu_rolling", DEX5S_ROLLING_FRICTION),
    ):
        hand_mu = shape_field(env, hand, field)
        if evaluation:
            values = torch.full((len(ids), hand_mu.shape[1]), nominal, device=env.device, dtype=hand_mu.dtype)
        else:
            scales = _sample(
                (len(ids), hand_mu.shape[1]),
                DEX5S_ROTATIONAL_FRICTION_SCALE_RANGE,
                env.device,
                "log_uniform",
            ).to(dtype=hand_mu.dtype)
            values = nominal * scales
            if field == "shape_material_mu_torsional" and low_torsion_fraction:
                # Preserve the RNG stream used by the original material randomization.
                generator = torch.Generator(device=env.device).manual_seed(int(env.cfg.seed) + 501)
                count = round(len(ids) * low_torsion_fraction)
                selected = torch.randperm(len(ids), device=env.device, generator=generator)[:count]
                draws = torch.rand((count, 1), device=env.device, generator=generator, dtype=hand_mu.dtype)
                lo, hi = low_torsion_range
                values[selected] = lo * (hi / lo) ** draws
                mask = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
                mask[ids[selected]] = True
                env.dex5s_low_torsion_worlds = mask
        sync_split_hand_shape_values(hand, values)
        hand_mu[ids] = torch.where(collision, values, hand_mu[ids])
        shape_field(env, obj, field)[ids] = 0.0
    if randomize_contacts:
        from .dex5s_domain_randomization import randomize_contact_solver

        randomize_contact_solver(env, ids, hand, collision)
    notify_shapes_changed(env)


def randomize_drive(env, env_ids):
    from unitree_dex5s_pen_spin.hand.physics.operations import (
        sample_independent_two_sided_scales,
    )

    hand = env.scene["robot"]
    ids = resolve_env_ids(env, env_ids)
    env.dex5s_friction_randomization.reset(ids)
    for field, nominal, ranges, write in (
        ("stiffness", env.nominal_kp, env.pd_p_range, hand.write_joint_stiffness_to_sim_index),
        ("damping", env.nominal_kd, env.pd_d_range, hand.write_joint_damping_to_sim_index),
    ):
        scale = sample_independent_two_sided_scales(
            (len(ids), hand.num_joints),
            low=ranges[0],
            high=ranges[1],
            device=env.device,
            dtype=nominal.dtype,
        )
        value = nominal[ids] * scale
        write(**{field: value}, env_ids=ids)


class Dex5sSolverData(CanonicalData):
    @property
    def qpos(self):
        return wp.to_torch(self.bridge.solver.mjw_data.qpos)

    @property
    def qvel(self):
        return wp.to_torch(self.bridge.solver.mjw_data.qvel)


def named_index(model, kind, name):
    lookup = getattr(model, kind)
    matches = [
        i
        for i in range(getattr(model, f"n{kind}" if kind != "joint" else "njnt"))
        if lookup(i).name == name
        or lookup(i).name.endswith("_" + name)
        or lookup(i).name.endswith("/" + name)
    ]
    if len(matches) != 1:
        raise ValueError(f"Cannot map Dex5s {kind} {name}: {matches}")
    return matches[0]


class Dex5sPenBridge(PhysicsBridge):
    """Keep the pen's MJCF geometry mapping and get the hand from the USD-built solver."""

    site_names = TRACKING_LINK_SITE_NAMES

    def __init__(self, env):
        super().__init__(env)
        env.sim.data = Dex5sSolverData(env, self)
        model = self.solver.mj_model
        kinds = np.zeros(model.ngeom, dtype=np.int32)
        ground = self.geom_map[self.canonical.geom("ground").id]
        kinds[ground] = 2
        for geom in self.canonical.geom_contype.nonzero()[0]:
            if self.canonical.geom(geom).name.startswith("object/"):
                kinds[self.geom_map[geom]] = 1
        if not (kinds == 1).any() or not model.geom_contype[ground]:
            raise ValueError("Pen and ground must both have collision geometry")
        self.pen_ground_kinds = wp.array(kinds, dtype=int, device=env.device)
        self.pen_ground_found = torch.zeros(env.num_envs, device=env.device)
        self.pen_ground_found_wp = wp.from_torch(self.pen_ground_found)
        hand = env.scene["robot"]
        if "fingertip_random_force" in env._task_events:
            self.wrench_body_ids["robot"] = [named_index(model, "body", name) for name in hand.body_names]
        self.palm_id = named_index(model, "body", TRACKING_PALM_BODY_NAME)
        joints = [named_index(model, "joint", name) for name in TRACKING_JOINT_NAMES]
        self.hand_qpos = model.jnt_qposadr[joints]

        # Both palm frames share axes and origin. Carry the original tip sites over
        # at joint zero, using the USD distal links' own local frames.
        from .config.constants import REFERENCE_SITES

        body_names = [REFERENCE_SITES[name][0] for name in self.site_names]
        self.tip_body_ids = np.array([named_index(model, "body", name) for name in body_names])
        source_tips = np.array([REFERENCE_SITES[name][1] for name in self.site_names])
        data = mujoco.MjData(model)
        data.qpos[self.hand_qpos] = 0
        mujoco.mj_kinematics(model, data)
        palm_rotation = data.xmat[self.palm_id].reshape(3, 3)
        world_tips = source_tips @ palm_rotation.T + data.xpos[self.palm_id]
        orientations = data.xmat[self.tip_body_ids].reshape(-1, 3, 3)
        self.tip_offsets = np.einsum("nij,ni->nj", orientations, world_tips - data.xpos[self.tip_body_ids])
        hand.site_names = list(self.site_names)
        body_indices = [hand.body_names.index(name) for name in body_names]
        hand.indexing = SimpleNamespace(
            site_body_ids=torch.tensor(body_indices, device=env.device, dtype=torch.long),
            site_pos=torch.as_tensor(self.tip_offsets, device=env.device, dtype=torch.float32),
            site_quat=torch.tensor((0.0, 0.0, 0.0, 1.0), device=env.device).repeat(len(self.site_names), 1),
        )

    def reference_tips(self, joint_pos):
        model = self.solver.mj_model
        data = mujoco.MjData(model)
        tips = np.empty((len(joint_pos), len(self.site_names), 3), dtype=np.float32)
        for row, joints in zip(tips, joint_pos.cpu().numpy(), strict=True):
            data.qpos[self.hand_qpos] = joints
            mujoco.mj_kinematics(model, data)
            tip_rotation = data.xmat[self.tip_body_ids].reshape(-1, 3, 3)
            world = data.xpos[self.tip_body_ids] + np.einsum("nij,nj->ni", tip_rotation, self.tip_offsets)
            row[:] = (world - data.xpos[self.palm_id]) @ data.xmat[self.palm_id].reshape(3, 3)
        return torch.from_numpy(tips).to(joint_pos.device)


class Dex5sPenEnv(DexManagerBasedRLEnv):
    physics_bridge_type = Dex5sPenBridge

    def _setup_robot_dynamics(self):
        from unitree_dex5s_pen_spin.hand.parameters import (
            ControlCfg,
            RandomizationJointFrictionCfg,
        )
        from unitree_dex5s_pen_spin.hand.physics.joint_friction import (
            Dex5sJointFrictionRandomization,
        )
        from unitree_dex5s_pen_spin.hand.sim.assets.dex5s_friction import (
            Dex5sJointFriction,
        )
        from unitree_dex5s_pen_spin.hand.sim.assets.dex5s_joint_limits import (
            apply_joint_limit_parameters,
        )

        hand = self.scene["robot"]
        apply_joint_limit_parameters(hand)
        self.dex5s_friction = Dex5sJointFriction(hand)
        self.dex5s_friction_randomization = Dex5sJointFrictionRandomization(
            hand, self.dex5s_friction, RandomizationJointFrictionCfg()
        )
        kp, kd = (hand.data.joint_stiffness.torch, hand.data.joint_damping.torch)
        self.nominal_kp, self.nominal_kd = kp.clone(), kd.clone()
        control = ControlCfg()
        self.pd_p_range = control.torque_pd_p_scale_range
        self.pd_d_range = control.torque_pd_d_scale_range


def retarget_dex5s_joints(motion):
    hand = motion._env.scene["robot"]
    signs = motion._frames["joint_pos"].new_tensor(
        [-1 if joint in FLIPPED_JOINTS else 1 for joint in motion.joint_names]
    )
    limits = hand.data.joint_pos_limits.torch[0]
    joint_pos = (motion._frames["joint_pos"] * signs).clamp(limits[:, 0], limits[:, 1])
    motion._frames["joint_pos"] = joint_pos
    motion._frames["joint_vel"] = torch.cat(
        [
            finite_diff(clip, motion.group.frame_dt)
            for clip in joint_pos.split((motion._trajectory_ends - motion._trajectory_starts).tolist())
        ]
    )


def dropped(env, drop_below_palm_m=None):
    if drop_below_palm_m is None:
        drop_below_palm_m = env.command_manager.get_term("motion").settings.drop_below_palm_m
    palm_z = env.scene["robot"].data.root_link_pos_w.torch[:, 2]
    return env.scene["object"].data.root_link_pos_w.torch[:, 2] < palm_z - drop_below_palm_m
