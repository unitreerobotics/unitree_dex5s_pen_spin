"""State/context readers and reward-phase capture for pen tracking."""

import torch
from isaaclab.utils.math import matrix_from_quat

from unitree_dex5s_pen_spin.backend.runtime import (
    nominal,
)

from .rotations import mm, mv, quat_to_mat
from .state import pack


class SimReader:
    def _read_actuator_defaults(self):
        ids = self.robot.indexing.ctrl_ids.long()
        return dict(
            kp=nominal(self.env, "actuator_gainprm", ids)[:, 0],
            kd=nominal(self.env, "actuator_biasprm", ids)[:, 2],
            # Effort limits are shared across environments in the current task.
            force_limit=self.env.actuator_force_limit[0].clone(),
            gear=nominal(self.env, "actuator_gear", ids)[:, 0],
        )

    def refresh_frame(self):
        root = self.robot.data.root_link_pose_w.torch
        self.palm_pos = root[:, :3].clone()
        self.palm_rot = matrix_from_quat(root[:, 3:])

    def state(self):
        physics = self.env.sim.data
        obj = self.obj.indexing
        hand = self.robot.indexing

        def gather(array, addresses):
            return array.index_select(1, addresses.long().reshape(-1))

        center, orientation = gather(physics.qpos, obj.free_joint_q_adr).split((3, 4), -1)
        velocity, spin = gather(physics.qvel, obj.free_joint_v_adr).chunk(2, dim=1)
        world_to_palm = self.palm_rot.mT
        pen_to_world = quat_to_mat(orientation)
        # MuJoCo free joints use world linear velocity but body angular velocity.
        linear = mv(world_to_palm, velocity)
        angular = mv(world_to_palm, mv(pen_to_world, spin))
        return pack(
            gather(physics.qpos, hand.joint_q_adr),
            gather(physics.qvel, hand.joint_v_adr),
            mv(world_to_palm, center - self.palm_pos),
            mm(world_to_palm, pen_to_world),
            linear,
            angular,
        )

    def context(self):
        """Startup simulator parameters per world; the exact per-joint Kp/Kd ratios stay last."""
        defaults = self.actuator_defaults
        kp, kd = (self.robot.data.joint_stiffness.torch, self.robot.data.joint_damping.torch)
        kp_ratio = kp / defaults["kp"].clamp_min(1e-8)
        # The MJCF stores -kd; guard its magnitude so a near-zero default cannot flip the sign.
        kd_ratio = kd / (-defaults["kd"]).clamp_min(1e-8)
        terms = [*self.context_terms(), ("actuator_kp_ratios", kp_ratio), ("actuator_kd_ratios", kd_ratio)]
        self.context_names = [(name, value.shape[-1]) for name, value in terms]
        return torch.cat([value for _, value in terms], -1)

    def _attach_step_end(self):
        """Record each row's end-of-step state before a terminated row is reset."""
        env = self.env

        def capture(ids):
            del ids
            self.step_end = dict(
                state=self.state(),
                processed_action=env.action_manager.get_term("joint_pos").processed_action.clone(),
                executed_target=self.executed_target().clone(),
            )

        self._capture_step_end = capture
        env.pre_reset_callbacks.append(capture)

    def detach_capture(self):
        self.env.reward_callbacks.remove(self._capture)
        self.env.pre_reset_callbacks.remove(self._capture_step_end)
