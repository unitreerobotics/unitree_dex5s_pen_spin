"""Pen tracking adapter: exact reference playback and differentiable task terms.

Imagination replays the deterministic reference and maintains EMA/camera state.
External wrenches are held at the sampled replay value during imagination.
"""

import torch
from isaaclab.utils.math import matrix_from_quat

from unitree_dex5s_pen_spin.backend.runtime import (
    actuator_force,
    external_wrench_w,
    geom_size,
    nominal,
    shape_field,
)
from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import transitions
from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.curriculum import curriculum_progress

from .kinematics import HandKinematics
from .rotations import axis_angle_to_mat, mm
from .sim import SimReader
from .state import MEMORY_DIMS, NUM_J, unpack


def pen_memory_dims(num_joints=NUM_J, object_feat_dim=6):
    """Controller/command memory widths; per-joint fields follow the hand's joint count."""
    j = num_joints
    return dict(
        MEMORY_DIMS,
        c1=j,
        c2=j,
        a1=j,
        a2=j,
        cage=j,
        time=1,
        start=1,
        end=1,
        limits=j,
        tracker_raw=object_feat_dim,
        tracker_obs=object_feat_dim,
        tracker_dropped=1,
        tracker_age=1,
        tracker_bias_pos=3,
        tracker_bias_rot=9,
        encoder_bias=j,
        prev_target=j,
    )


class PenMDP:
    def __init__(self, reader):
        robot, env = reader.robot, reader.env
        data = robot.data
        self.kin = reader.kin
        self.default = data.default_joint_pos.torch[0].clone()
        self.lower = data.joint_pos_limits.torch[0, :, 0].clone()
        self.upper = data.joint_pos_limits.torch[0, :, 1].clone()
        self.dt = env.step_dt
        self.motion = env.command_manager.get_term("motion")
        action_term = env.action_manager.get_term("joint_pos")
        self.alpha = action_term.cfg.alpha
        self.action_scale = (
            action_term._scale[0] if torch.is_tensor(action_term._scale) else action_term._scale
        )
        self.residual_clip = action_term.cfg.residual_clip
        # Share reward weights between simulation and imagination.
        rewards = env.reward_manager
        self.action_rate_weight = rewards.get_term_cfg("action_rate").weight
        self.action_accel_weight = rewards.get_term_cfg("action_accel").weight
        self.finger_collision_weight = rewards.get_term_cfg("finger_collision").weight
        self.has_ground_contact = "pen_ground_contact" in env.metrics_manager.substeps
        if self.has_ground_contact:
            params = env.termination_manager.get_term_cfg("dropped").params
            self.drop_below_palm_m = params["drop_below_palm_m"]
            self.ground_drop_steps = params["ground_contact_drop_steps"]
            self.world_up = reader.palm_rot[0, 2].clone()
        position_cfg, rotation_cfg = (rewards.get_term_cfg(name) for name in ("object_pos", "object_rot"))
        self.link_sigma = rewards.get_term_cfg("link_pos").params["sigma"]
        self.joint_sigma = rewards.get_term_cfg("joint_pos").params["sigma"]
        self.link_weight = rewards.get_term_cfg("link_pos").weight
        self.joint_weight = rewards.get_term_cfg("joint_pos").weight
        self.torque_weight = rewards.get_term_cfg("torque").weight
        excess_cfg = rewards.get_term_cfg("torque_excess")
        self.torque_excess_weight = excess_cfg.weight
        self.torque_excess_threshold = float(excess_cfg.params.get("threshold", 0.85))
        self.mech_power_weight = rewards.get_term_cfg("mech_power").weight
        self.position_sigma = position_cfg.params["sigma"]
        self.position_weight = position_cfg.weight
        self.axis_point_radius_m = rotation_cfg.params["axis_point_radius_m"]
        self.rotation_point_sigma = rotation_cfg.params["sigma"]
        self.rotation_weight = rotation_cfg.weight
        self.reference_contact_weight = (
            rewards.get_term_cfg("reference_contact").weight
            if "reference_contact" in rewards.active_terms
            else 0.0
        )
        axial_cfg = (
            rewards.get_term_cfg("reference_contact_axial")
            if "reference_contact_axial" in rewards.active_terms
            else None
        )
        self.reference_contact_axial_weight = axial_cfg.weight if axial_cfg else 0.0
        self.reference_contact_axial_params = axial_cfg.params if axial_cfg else {}
        surface_cfg = (
            rewards.get_term_cfg("reference_contact_surface")
            if "reference_contact_surface" in rewards.active_terms
            else None
        )
        self.reference_contact_surface_weight = surface_cfg.weight if surface_cfg else 0.0
        self.reference_contact_surface_params = surface_cfg.params if surface_cfg else {}
        if surface_cfg:
            if (
                self.motion.reference_contact_anchors is None
                or "hand_normal" not in self.motion.reference_contact_anchors
            ):
                raise ValueError("Surface reward requires schema-3 annotations")
        if axial_cfg or surface_cfg:
            if self.motion.reference_contact_anchors is None:
                raise ValueError("Axial reference reward requires schema-2 annotations")
            names = self.motion.reference_contact_metadata["names"]
            self.reference_anchor_ids = [reader.kin.names.index("robot/" + name) for name in names]
        self.reference_contact_signature = self.motion.reference_contact_signature
        self.num_joints = len(self.motion.joint_names)
        self.num_links = len(self.motion.cfg.link_names)
        self.object_feat_dim = 6
        self.command_dim = self.num_joints + self.object_feat_dim + 3 * self.num_links

        self.nominal_limits = nominal(env, "actuator_forcerange", robot.indexing.ctrl_ids)[:, 1]
        self.pos_bound_m = self.motion.cfg.pos_bound_m
        self.joint_vel_scale = float(env.cfg.observations["policy"].joint_vel.scale)
        self.tracker_enabled = env.cfg.observations["policy"].enable_corruption
        self.tracker_params = env.observation_manager.cfg["policy"].object_pose.params
        self.action_cfg = env.cfg.actions["joint_pos"]
        self.pos_term_threshold = float(
            env.termination_manager.get_term_cfg("pen_pos_limit").params["threshold"]
        )
        self.tilt_term_cos = float(
            torch.cos(
                torch.tensor(
                    float(env.termination_manager.get_term_cfg("pen_tilt_limit").params["threshold_deg"])
                    * (torch.pi / 180.0)
                )
            )
        )
        self.env = env
        import hashlib

        digest = hashlib.sha256()
        for field in self._reference_fields:
            digest.update(self.motion._frames[field].cpu().numpy().tobytes())
        digest.update(self.motion.group.trajectory_end.cpu().numpy().tobytes())
        self.reference_signature = digest.hexdigest()

    _reference_fields = ("joint_pos", "object_pose", "link_pos")

    @staticmethod
    def _frame_index(memory):
        first = memory["start"]
        last = memory["end"] - 1
        cursor = first + memory["time"].relu()
        return torch.minimum(cursor, last).squeeze(-1).to(torch.long)

    def reference(self, memory):
        indices = self._frame_index(memory)
        return tuple(self.motion._frames[key][indices] for key in self._reference_fields)

    def _frozen_joints(self, memory, target):
        """A freeze can start only on a tick that began idle."""
        cfg = self.action_cfg
        strength = 1.0
        if cfg.mask_curriculum_term:
            strength = curriculum_progress(self.env, cfg.mask_curriculum_term, 0.0)
        idle = memory["mask_active"].eq(0)
        ticks = memory["mask_remaining"] - (~idle).float()
        begin = idle & torch.rand_like(ticks).lt(strength * cfg.mask_prob)
        ongoing = (~idle) & ticks.gt(0)
        picks = torch.topk(torch.rand_like(target), k=cfg.mask_num_dofs).indices
        choice = torch.zeros_like(target).scatter_(-1, picks, 1.0)
        saved_mask = memory["mask"].masked_fill(~ongoing, 0.0)
        selected = torch.where(begin, choice, saved_mask)
        shortest = cfg.mask_duration_min
        longest = transitions.freeze_duration(shortest, cfg.mask_duration_max, strength)
        duration = torch.randint(shortest, 1 + longest, size=ticks.size(), device=ticks.device)
        memory["mask_active"] = (ongoing | begin).float()
        memory["mask_remaining"] = torch.where(begin, duration.float(), ticks)
        memory["mask"] = selected
        use_old = memory["age"].gt(0) & selected.bool()
        return torch.where(use_old, memory["prev_target"], target)

    def control_target(self, action, memory, bias):
        previous = memory["c1"]
        adjustment = transitions.filtered_residual(
            action, previous, self.alpha, self.action_scale, self.residual_clip
        )
        desired = self.reference(memory)[0] + adjustment - bias
        if self.action_cfg.mask_prob > 0:
            desired = self._frozen_joints(memory, desired)
        memory["prev_target"] = desired
        return adjustment, desired

    def links(self, q, qd, kin=None):
        """Palm-frame positions of the tracked fingertip sites."""
        kin = self.kin.forward(q, qd) if kin is None else kin
        return self.kin.tips(kin)[0]

    def pen_features(self, position, rotation):
        from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import (
            encode_pen_features,
        )

        return encode_pen_features(position, rotation[..., :, 0], pos_bound_m=self.pos_bound_m)

    def reference_features(self, pose):
        from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import (
            encode_pen_pose,
        )

        return encode_pen_pose(pose, pos_bound_m=self.pos_bound_m)

    def pd_torque(self, x, u, context=None, *, limits=None):
        q, qd, *_ = unpack(x)
        # The simulator context ends with the per-joint kp and kd ratios.
        j = self.num_joints
        kp = self.kp_default * context[..., -2 * j : -j]
        kd = self.kd_default * context[..., -j:]
        if limits is None:
            limits = self.force_limit
        effort = kp * (u - q) + kd * qd
        return effort.clamp(-limits, limits)

    def rewards(self, x1, memory, action, residual, contact, torque, hand_pen_contact):
        q, qd, pos, rot, *_ = unpack(x1)
        ref_q, ref_pose, ref_links = self.reference(memory)
        kin = (
            self.kin.forward(q, qd)
            if (self.reference_contact_axial_weight or self.reference_contact_surface_weight)
            else None
        )
        links = self.links(q, qd, kin)
        ref_rot = matrix_from_quat(ref_pose[..., 3:])
        terms = {
            "object_pos": self.position_weight
            * transitions.gaussian_score((pos - ref_pose[..., :3]).norm(dim=-1), self.position_sigma),
            "object_rot": self.rotation_weight
            * transitions.axis_point_score(
                pos,
                rot[..., :, 0],
                ref_pose[..., :3],
                ref_rot[..., :, 0],
                self.axis_point_radius_m,
                self.rotation_point_sigma,
            ),
            "link_pos": self.link_weight
            * transitions.gaussian_score((links - ref_links).norm(dim=-1), self.link_sigma).mean(-1),
            "joint_pos": self.joint_weight
            * transitions.joint_score(q - ref_q, self.upper - self.lower, self.joint_sigma),
            "action_rate": self.action_rate_weight * transitions.action_rate_sq(action, memory["a1"]),
            "action_accel": self.action_accel_weight
            * transitions.action_accel_sq(action, memory["a1"], memory["a2"]),
            "torque": self.torque_weight * (torque / self.nominal_limits).square().sum(-1),
        }
        terms["torque_excess"] = self.torque_excess_weight * transitions.soft_torque_excess(
            torque, memory["limits"], threshold=self.torque_excess_threshold
        )
        terms["mech_power"] = self.mech_power_weight * transitions.mechanical_power(torque, qd)
        terms["finger_collision"] = self.finger_collision_weight * (
            contact[..., :-1] if self.has_ground_contact else contact
        ).sum(-1)
        if self.reference_contact_weight:
            from unitree_dex5s_pen_spin.tasks.pen_spin.reference_contact import (
                contact_score,
            )

            if hand_pen_contact is None:
                raise ValueError("Reference contact reward requires measured or predicted hand/pen contact")
            frame = self._frame_index(memory)
            weights = self.motion.reference_contact_weights[frame]
            terms["reference_contact"] = self.reference_contact_weight * contact_score(
                hand_pen_contact, weights
            )
            if self.reference_contact_axial_weight:
                from unitree_dex5s_pen_spin.tasks.pen_spin.reference_contact import (
                    axial_contact_score,
                )

                anchors = self.motion.reference_contact_anchors
                ids = self.reference_anchor_ids
                terms["reference_contact_axial"] = self.reference_contact_axial_weight * axial_contact_score(
                    hand_pen_contact,
                    weights,
                    anchors["hand_anchor"][frame],
                    anchors["object_anchor"][frame],
                    anchors["anchor_valid"][frame],
                    kin[0][:, ids],
                    kin[1][:, ids],
                    pos,
                    rot[..., :, 0],
                    **self.reference_contact_axial_params,
                )
            if self.reference_contact_surface_weight:
                from unitree_dex5s_pen_spin.tasks.pen_spin.reference_contact import (
                    surface_contact_score,
                )

                anchors = self.motion.reference_contact_anchors
                ids = self.reference_anchor_ids
                terms["reference_contact_surface"] = (
                    self.reference_contact_surface_weight
                    * surface_contact_score(
                        hand_pen_contact,
                        weights,
                        anchors["hand_anchor"][frame],
                        anchors["hand_normal"][frame],
                        anchors["surface_valid"][frame],
                        kin[0][:, ids],
                        kin[1][:, ids],
                        pos,
                        rot[..., :, 0],
                        memory["surface_geometry"],
                        **self.reference_contact_surface_params,
                    )
                )
        terms = {name: value * self.dt for name, value in terms.items()}
        return sum(terms.values()), terms

    def termination(self, x, memory, contact=None):
        _, _, pos, rot, *_ = unpack(x)
        _, ref, _ = self.reference(memory)
        position = torch.sigmoid(((pos - ref[..., :3]).norm(dim=-1) - self.pos_term_threshold) / 0.002)
        from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.observations import (
            pen_axis_cosine,
        )

        cosine = pen_axis_cosine(rot, matrix_from_quat(ref[..., 3:]))
        orientation = torch.sigmoid((self.tilt_term_cos - cosine) / 0.02)
        survive = (1 - position) * (1 - orientation)
        if self.has_ground_contact:
            vertical = (pos * self.world_up).sum(-1)
            height_drop = torch.sigmoid((-self.drop_below_palm_m - vertical) / 0.002)
            survive = survive * (1 - height_drop)
            if contact is not None:
                probability = contact[..., -1]
                steps = self.ground_drop_steps
                sustained = memory["ground_contact_history"][..., steps - 2] * probability
                survive = survive * (1 - sustained)
        return 1 - survive

    def advance_ground_contact(self, memory, contact):
        previous = memory["ground_contact_history"]
        probability = contact[..., -1:]
        memory["ground_contact_history"] = torch.cat((probability, previous[:, :-1] * probability), -1)

    def observation(self, x, memory):
        q, qd, pos, rot, *_ = unpack(x)
        ref_q, ref_pose, ref_links = self.reference(memory)
        command = torch.cat((ref_q, self.reference_features(ref_pose), ref_links.flatten(-2)), -1)
        return torch.cat(
            (command, q - self.default, qd * self.joint_vel_scale, self.pen_features(pos, rot), memory["a1"]),
            -1,
        )

    def policy_observation(self, x, memory, auxiliary):
        from unitree_dex5s_pen_spin.tasks.pen_spin.config.policy import (
            JOINT_POS_NOISE,
            JOINT_VEL_NOISE,
        )

        obs = self.observation(x, memory)
        if not self.tracker_enabled:
            return obs
        q, qd, pos, rot, *_ = unpack(x)
        p = self.tracker_params
        bias_rot = memory["tracker_bias_rot"].reshape(-1, 3, 3)
        offset, axis, angle = transitions.uniform_pose_noise(
            pos, p["jitter_pos_range_m"], p["jitter_rot_range_rad"]
        )
        rotation = mm(axis_angle_to_mat(axis, angle), mm(bias_rot, rot))
        position = pos + memory["tracker_bias_pos"] + offset
        raw = self.pen_features(position, rotation)
        roll = torch.rand_like(memory["tracker_dropped"])
        dropped = transitions.dropout_step(
            memory["tracker_dropped"] > 0,
            memory["tracker_age"],
            roll,
            p["rollout_dropout_prob"],
            int(p["max_dropout_ticks"]),
            p["dropout_continue_prob"],
        )
        tracked = torch.where(dropped, memory["tracker_obs"], memory["tracker_raw"])
        memory.update(
            tracker_raw=raw,
            tracker_obs=tracked,
            tracker_dropped=dropped.float(),
            tracker_age=torch.where(dropped, memory["tracker_age"] + 1, 0),
        )
        return torch.cat(
            (
                obs[..., : self.command_dim],
                q
                - self.default
                + memory["encoder_bias"]
                + torch.empty_like(q).uniform_(-JOINT_POS_NOISE, JOINT_POS_NOISE),
                qd * self.joint_vel_scale + torch.empty_like(qd).uniform_(-JOINT_VEL_NOISE, JOINT_VEL_NOISE),
                tracked,
                memory["a1"],
            ),
            -1,
        )

    @staticmethod
    def flatten_history(history):
        return history[:, -1]


class PenSimReader(SimReader):
    def __init__(self, env):
        self.env, self.device = env, env.device
        self.robot, self.obj = env.scene["robot"], env.scene["object"]
        bridge = env._physics_bridge
        index = self.robot.indexing
        body_names = dict(zip(index.body_ids.tolist(), self.robot.body_names, strict=True))
        self.kin = HandKinematics(
            env.sim.mj_model,
            sorted(body_names),
            index.joint_ids.tolist(),
            env.device,
            site_bodies=bridge.tip_body_ids,
            site_offsets=bridge.tip_offsets,
        )
        self.kin.names = ["robot/" + body_names[i] for i in self.kin.body_ids]
        self.refresh_frame()
        self.mdp = PenMDP(self)
        self.memory_dims = pen_memory_dims(self.mdp.num_joints, self.mdp.object_feat_dim)
        if self.mdp.reference_contact_surface_weight:
            self.memory_dims["surface_geometry"] = 2
            self.surface_shaft_ids = self.obj.find_geoms("shaft")[0]
        if self.mdp.has_ground_contact:
            self.memory_dims["ground_contact_history"] = self.mdp.ground_drop_steps - 1
        if self.mdp.action_cfg.mask_prob:
            self.memory_dims.update(mask=self.mdp.num_joints, mask_remaining=1, mask_active=1)
        self.actuator_defaults = self._read_actuator_defaults()
        for key, attr in (
            ("kp", "kp_default"),
            ("kd", "kd_default"),
            ("force_limit", "force_limit"),
            ("gear", "gear"),
        ):
            setattr(self.mdp, attr, self.actuator_defaults[key].to(self.device))
        # The world model predicts the same per-link contact flags the penalty counts.
        self.collision_term = env.reward_manager.get_term_cfg("finger_collision").func
        from unitree_dex5s_pen_spin.tasks.pen_spin.contact_layout import (
            HandPenContactBinding,
        )

        self.hand_pen_binding = HandPenContactBinding(env.scene["hand_pen_contact"], self.device)
        self.hand_pen_contact_names = list(self.hand_pen_binding.names)
        self.wm_contact_terms = self.contact_context_terms() if env.cfg.dex5s_wm_contact_context else []
        self.wm_contact_dim = sum(values.shape[-1] for _, values in self.wm_contact_terms)
        self.xi = self.context()
        self.reward_snapshot = None

    def flatten_memory(self, memory):
        """Use the same ordered fields for replay writes and reads, including optional masks."""
        return torch.cat([memory[key] for key in self.memory_dims], -1)

    def unflatten_memory(self, value):
        return dict(zip(self.memory_dims, value.split(tuple(self.memory_dims.values()), -1)))

    def context_terms(self):
        """Every startup DR parameter of the pen task, except the actuator gains."""
        from unitree_dex5s_pen_spin.backend.privileged import (
            DR_PARAM_NAMES,
            dr_params_privileged,
        )
        from unitree_dex5s_pen_spin.backend.terms import SceneEntityCfg

        env = self.env
        hand_geoms = (".*",)
        robot_cfg = SceneEntityCfg(
            "robot", geom_names=hand_geoms, actuator_names=(".*",), joint_names=(".*",)
        )
        object_cfg = SceneEntityCfg("object", body_names=("pen",), geom_names=("shaft",))
        for cfg in (robot_cfg, object_cfg):
            cfg.resolve(env.scene)
        summary = dr_params_privileged(env, robot_cfg=robot_cfg, object_cfg=object_cfg)
        return [
            *zip(DR_PARAM_NAMES, summary.split(1, -1), strict=True),
            ("object_com_local", self.obj.data.body_com_pos_b.torch[:, 0]),
            *self.wm_contact_terms,
        ]

    def contact_context_terms(self):
        """Startup contact draws, consumed only by the learned dynamics."""
        from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_domain_randomization import (
            MESH_SCALES,
        )

        env, hand = self.env, self.robot
        from unitree_dex5s_pen_spin.hand.physics.contact_materials import (
            ordered_hand_shapes,
        )

        representative_shapes = ordered_hand_shapes(hand)
        shapes = torch.tensor(representative_shapes, device=hand.device, dtype=torch.long)
        torsion = shape_field(env, hand, "shape_material_mu_torsional")[:, shapes]
        pad_scale = torsion.new_ones((env.num_envs, 1))
        if hasattr(env, "dex5s_pad_buckets"):
            pad_scale[:, 0] = torsion.new_tensor(MESH_SCALES)[env.dex5s_pad_buckets]
        solver = getattr(env, "dex5s_solver_context", None)
        if solver is None:
            solver = torsion.new_ones((env.num_envs, 8))  # Nominal contact in play.
        return [
            ("log_torsional_friction_per_geom", torsion.clamp_min(1e-8).log()),
            ("silicone_and_metal_sliding_friction", env.dex5s_sliding_context),
            ("finger_pad_mesh_scale", pad_scale),
            ("palm_thumb_contact_solver_scales", solver[:, :4]),
            ("other_fingers_contact_solver_scales", solver[:, 4:]),
        ]

    def torque_limits(self):
        """Read controller metadata without adding it to the network context."""
        return self.env.actuator_force_limit.clone()

    def memory(self):
        """Copy controller state before the simulator advances or resets rows."""
        env = self.env
        motion = self.mdp.motion
        manager = env.action_manager
        act = manager.get_term("joint_pos")

        def scalar(x):
            return x.reshape(-1, 1).float().clone()

        out = {
            "a1": manager.action.clone(),
            "a2": manager.prev_action.clone(),
            "encoder_bias": env.encoder_bias.clone(),
            "prev_target": act._targets.clone(),
            "limits": self.torque_limits(),
        }
        for key in ("c1", "c2"):
            out[key] = act.processed_action.clone()
        clocks = {
            "age": env.episode_length_buf,
            "time": motion.time_steps,
            "start": motion.trajectory_starts,
            "end": motion.trajectory_ends,
        }
        out.update({key: scalar(value) for key, value in clocks.items()})
        out["goal"] = torch.eye(3, device=self.device).reshape(1, 9).expand(env.num_envs, 9)
        if self.mdp.action_cfg.mask_prob:
            out.update(
                mask=act._mask_dofs.float(),
                mask_remaining=scalar(act._mask_remaining),
                mask_active=scalar(act._mask_active),
            )
        if self.mdp.reference_contact_surface_weight:
            out["surface_geometry"] = geom_size(env, self.obj, self.surface_shaft_ids)[:, 0, :2].clone()
        if self.mdp.has_ground_contact:
            streak = env.termination_manager.get_term_cfg("dropped").func.contact_steps
            history = torch.arange(1, self.mdp.ground_drop_steps, device=env.device)
            out["ground_contact_history"] = (streak[:, None] >= history).float()
        tracker = env.observation_manager.cfg["policy"].object_pose.func
        if hasattr(tracker, "rollout_state"):
            out.update(tracker.rollout_state(env))
        for key,width in self.memory_dims.items():
            if key not in out:
                out[key]=out["age"].new_zeros((env.num_envs,width))
        return out

    def executed_target(self):
        return self.env.action_manager.get_term("joint_pos")._targets.clone()

    def contact(self):
        contact = self.collision_term.group_contacts(self.env.scene["finger_collision"].data.found)
        if self.mdp.has_ground_contact:
            found = self.env.metrics_manager.substeps["pen_ground_contact"] > 0
            contact = torch.cat((contact, found[:, None].float()), dim=-1)
        return contact

    def hand_pen_contact(self):
        return self.hand_pen_binding.read()

    def attach_capture(self):
        """Record post-physics state and reward-phase labels each step, before any reset."""
        env = self.env

        def capture():
            self.reward_snapshot = {
                "physics": self.state(),
                "contact": self.contact().clone(),
                "hand_pen_contact": self.hand_pen_contact().clone(),
                "torque": actuator_force(env).clone(),
                "nan": env.termination_manager.get_term("unstable").clone(),
            }

        self._capture = capture
        env.reward_callbacks.append(capture)
        self._attach_step_end()


class PenObservations:
    def __init__(self, reader):
        self.reader, self.mdp = reader, reader.mdp
        joints, links = self.mdp.num_joints, 3 * self.mdp.num_links
        self.base_terms = {
            "motion": self.mdp.command_dim,
            "joint_pos": joints,
            "joint_vel": joints,
            "object_pose": self.mdp.object_feat_dim,
            "last_action": joints,
            "link_pos": links,
            "joint_pos_err": joints,
            "link_pos_err": links,
        }
        self.frame_dim = sum(self.base_terms.values())
        # Keep the original zero-filled joint slots and clip time for checkpoint compatibility.
        self.wm_contact_dim = reader.wm_contact_dim
        self.context_dim = reader.xi.shape[-1] - self.wm_contact_dim + self.frame_dim + joints + 1

    def auxiliary(self):
        source = self.reader
        pose = source.palm_pos
        spare = pose.new_zeros((len(pose), 9))
        fields = [pose, source.palm_rot.reshape(len(pose), 9), spare]
        for asset in (source.robot, source.obj):
            fields.append(external_wrench_w(asset).flatten(1))
        return torch.cat(fields, dim=1)

    @staticmethod
    def disturbance(auxiliary):
        return auxiliary.split([21, auxiliary.size(1) - 21], dim=1)[1]

    def frame(self, x, memory, auxiliary):
        joint, velocity = unpack(x)[:2]
        reference, _, sites = self.mdp.reference(memory)
        tracked = self.mdp.links(joint, velocity)
        clean = self.mdp.observation(x, memory)
        return torch.cat([clean, tracked.flatten(1), joint - reference, (tracked - sites).flatten(1)], dim=1)

    def context(self, x, memory, auxiliary, simulator_context):
        # Contact parameters are privileged inputs to dynamics only.
        parts = [self.frame(x, memory, auxiliary), memory["cage"], self.mdp.dt * memory["time"]]
        if self.wm_contact_dim:
            gains = 2 * self.mdp.num_joints
            count = simulator_context.size(-1) - gains - self.wm_contact_dim
            regular, _, actuation = simulator_context.split([count, self.wm_contact_dim, gains], dim=-1)
            parts.extend((regular, actuation))
        else:
            parts.append(simulator_context)
        return torch.cat(parts, dim=-1)

    def critic(self, context):
        return context.narrow(-1, 0, self.frame_dim)

    @staticmethod
    def dynamics(x, simulator_context, disturbance):
        return torch.cat([x, simulator_context, disturbance], dim=-1)
