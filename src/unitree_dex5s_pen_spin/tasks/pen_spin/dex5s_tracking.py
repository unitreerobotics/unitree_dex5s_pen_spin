"""Dex5s reference tracking with native geometry for simulation and imagination."""

import hashlib
from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.utils import configclass

from unitree_dex5s_pen_spin.backend.contacts import ContactMatch, GeomContactSensorCfg

from .config.constants import (
    DEX5S_LINKS,
    FIXED_WRIST_POSE_W,
    TRACKING_LINK_SITE_NAMES,
    TRACKING_SELF_COLLISION_GROUPS,
)
from .contact_layout import hand_pen_sensor_cfg
from .dex5s_profile import (
    Dex5sPenBridge,
    Dex5sPenEnv,
    build_hand_env_cfg,
    configure_dex5s_dynamics,
    configure_drop_terms,
    dex5s_robot,
    named_index,
    retarget_dex5s_joints,
)
from .mdp.actions import ResidualFilteredAction
from .mdp.commands import PenSpinReferenceCommand, PenSpinReferenceCommandCfg
from .reference_contact import (
    confidence_from_distance,
    estimate_model_distances,
    frame_signature,
)


def build_dex5s_tracking_cfg(
    task,
    *,
    playback=False,
    dex5s_domain_randomization=False,
    **kwargs,
):
    source = task.commands["motion"]
    motion = Dex5sTrackingCommandCfg(
        **{f.name: getattr(source, f.name) for f in fields(source) if f.name != "class_type"},
        evaluation=playback,
    )
    motion.fixed_wrist_pose_w = FIXED_WRIST_POSE_W
    task.commands["motion"] = motion
    robot = dex5s_robot(
        motion,
        mesh_variants=dex5s_domain_randomization,
    )
    configure_dex5s_dynamics(task, motion)
    if not playback:
        task.events["dex5s_drive"].mode = "startup"
    if dex5s_domain_randomization:
        from isaaclab.managers import EventTermCfg

        from .dex5s_domain_randomization import randomize_hand_physics

        task.events["dex5s_contact"].params["randomize_contacts"] = True
        task.events["dex5s_hand_physics"] = EventTermCfg(func=randomize_hand_physics, mode="startup")
    task.actions["joint_pos"].class_type = Dex5sResidualAction

    task.scene.sensors = (
        hand_pen_sensor_cfg(),
        GeomContactSensorCfg(
            name="finger_collision",
            primary=ContactMatch(
                mode="body", pattern=tuple(group[0] for group in TRACKING_SELF_COLLISION_GROUPS)
            ),
            secondary=ContactMatch(mode="geom", pattern=".*"),
        ),
    )
    configure_drop_terms(task, drop_steps=3, drop_below_palm_m=0.07)
    return build_hand_env_cfg(
        task, robot, Dex5sTrackingEnv, mesh_variants=dex5s_domain_randomization, **kwargs
    )


class Dex5sResidualAction(ResidualFilteredAction):
    def apply_actions(self):
        self._env.dex5s_friction.apply(self._targets, self._env.physics_dt)


class Dex5sTrackingBridge(Dex5sPenBridge):
    site_names = TRACKING_LINK_SITE_NAMES

    def __init__(self, env):
        super().__init__(env)
        hand, obj = env.scene["robot"], env.scene["object"]
        model = self.solver.mj_model
        nominal = deepcopy(model)
        env.sim.mj_model = nominal

        def ids(values):
            return torch.as_tensor(values, device=env.device, dtype=torch.long)

        index = hand.indexing
        index.mocap_id = -1
        index.body_ids = ids([named_index(model, "body", name) for name in hand.body_names])
        joint_ids = [named_index(model, "joint", name) for name in hand.joint_names]
        index.joint_ids = ids(joint_ids)
        index.joint_q_adr = ids(model.jnt_qposadr[joint_ids])
        index.joint_v_adr = ids(model.jnt_dofadr[joint_ids])
        hand.actuator_names = list(hand.joint_names)
        groups = [np.flatnonzero(model.actuator_trnid[:, 0] == joint) for joint in joint_ids]
        if any(len(group) == 0 for group in groups):
            raise ValueError("Expected a MuJoCo drive for every Dex5s joint")
        ctrl = [int(group[0]) for group in groups]
        index.ctrl_ids = ids(ctrl)
        self.actuator_map = dict(zip(ctrl, groups, strict=True))
        limits = hand.data.joint_effort_limits.torch[0].cpu().numpy()
        # Newton has split position/velocity actuators. Readers use one combined PD entry per joint.
        nominal.actuator_gainprm[ctrl, 0] = hand.data.joint_stiffness.torch[0].cpu().numpy()
        nominal.actuator_biasprm[ctrl, 2] = -hand.data.joint_damping.torch[0].cpu().numpy()
        nominal.actuator_forcerange[ctrl] = np.stack((-limits, limits), axis=-1)
        nominal.actuator_forcelimited[ctrl] = True

        from newton import ShapeFlags

        # Link subtrees can contain similarly named meshes. Resolve the binding by Newton shape id.
        shape_of_geom = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        newton_model = env.sim.backend_manager.get_model()
        flags = newton_model.shape_flags.numpy()
        native_geoms = [
            g
            for g, shape in enumerate(shape_of_geom)
            if shape >= 0
            and "/robot/" in model.geom(g).name
            and flags[shape] & int(ShapeFlags.COLLIDE_SHAPES)
        ]
        labels = newton_model.shape_label
        local_shape = {label: i for i, label in enumerate(hand.root_view.shape_labels)}
        shape_labels = [labels[shape_of_geom[g]] for g in native_geoms]
        shape_ids = [local_shape[label] for label in shape_labels]
        index.geom_ids, index.shape_ids = ids(native_geoms), ids(shape_ids)
        hand.geom_names = [label.split("/robot/", 1)[1] for label in shape_labels]

        obj_index = obj.indexing
        native_obj_body = self.body_map[int(obj_index.body_ids[0])]
        obj_index.body_ids = ids([native_obj_body])
        free = model.body_jntadr[native_obj_body]
        q, v = model.jnt_qposadr[free], model.jnt_dofadr[free]
        obj_index.free_joint_q_adr = ids(list(range(q, q + 7)))
        obj_index.free_joint_v_adr = ids(list(range(v, v + 6)))
        obj_index.geom_ids = ids([self.geom_map[int(g)] for g in obj_index.geom_ids])
        self.geom_map = {g: g for g in range(model.ngeom)}

    def actuator_force(self):
        return super().actuator_force()

    def reference_contacts(self, motion):
        env = self.env
        model = deepcopy(env.sim.mj_model)
        obj = env.scene["object"]
        objects = obj.indexing.geom_ids.cpu().numpy()
        # Match the nominal uniform cylinder pen (230 mm length, 16 mm diameter).
        geoms = dict(zip(obj.geom_names, objects, strict=True))
        model.geom_size[geoms["shaft"], :2] = (0.008, 0.115)
        bodies = [named_index(model, "body", name) for name in DEX5S_LINKS]
        groups = [np.flatnonzero(model.geom_bodyid == body) for body in bodies]
        group = SimpleNamespace(
            joint_pos=motion._frames["joint_pos"],
            object_pose=motion._frames["object_pose"],
            frame_dt=motion.group.frame_dt,
            trajectory_end=motion.group.trajectory_end,
        )
        distance, active, anchors = estimate_model_distances(
            model,
            group,
            groups,
            objects,
            self.hand_qpos,
            self.palm_id,
            int(obj.indexing.free_joint_q_adr[0]),
            bodies,
            int(obj.indexing.body_ids[0]),
            True,
        )
        confidence = confidence_from_distance(distance, active, group.trajectory_end.cpu().tolist())
        motion.reference_contact_weights = torch.as_tensor(confidence, device=env.device)
        motion.reference_contact_metadata = {"names": list(DEX5S_LINKS)}
        motion.reference_contact_anchors = {
            name: torch.as_tensor(value, device=env.device) for name, value in anchors.items()
        }
        digest = hashlib.sha256(frame_signature(group, motion.clip_ids).encode())
        for value in (confidence, *anchors.values()):
            digest.update(value.tobytes())
        motion.reference_contact_signature = digest.hexdigest()


class Dex5sTrackingEnv(Dex5sPenEnv):
    physics_bridge_type = Dex5sTrackingBridge

    def _setup_robot_dynamics(self):
        super()._setup_robot_dynamics()
        hand = self.scene["robot"]
        self.actuator_force_limit = hand.data.joint_effort_limits.torch.clone()


class Dex5sTrackingCommand(PenSpinReferenceCommand):
    playback_clip: int | None = None

    def prepare_reset(self, env_ids):
        if self.playback_clip is None:
            return super().prepare_reset(env_ids)
        if not self.cfg.evaluation:
            torch.randint(self.group.num_trajectories, (len(env_ids),), device=self.device)
        self.trajectory_ids[env_ids] = self.playback_clip
        self.time_steps[env_ids] = 0
        self._hold_first_frame(env_ids)
        self._reset_prepared[env_ids] = True

    def _bind_mount_frame(self):
        super()._bind_mount_frame()
        retarget_dex5s_joints(self)
        bridge = self._env._physics_bridge
        self._frames["link_pos"] = bridge.reference_tips(self._frames["joint_pos"])
        if self.cfg.derive_reference_contacts:
            bridge.reference_contacts(self)


@configclass
class Dex5sTrackingCommandCfg(PenSpinReferenceCommandCfg):
    class_type: str = "unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_tracking:Dex5sTrackingCommand"
    evaluation: bool = False
    derive_reference_contacts: bool = False
