"""Opt-in shared Newton static/dynamic friction for training and identification.

Newton's native frictionloss has a single dry-friction limit and ignores dynamic
friction. Update that limit once per physics step using a Stribeck curve;
Newton still solves sticking/sliding constraints and passive viscous damping.
"""

import torch

PARAMETERS = (
    "stiffness",
    "damping",
    "effort_limit",
    "armature",
    "friction",
    "dynamic_friction",
    "viscous_friction",
)


def _configured_joint_values(hand, field):
    configured = getattr(hand.cfg.actuators["joints"], field)
    return (
        torch.tensor(
            [configured[n] for n in hand.joint_names],
            device=hand.device,
            dtype=torch.float32,
        )
        .expand_as(hand.data.joint_pos.torch)
        .clone()
    )


def friction_limit(velocity, static, dynamic, transition_speed):
    return dynamic + (static - dynamic) * torch.exp(-(velocity / transition_speed).square())


class Dex5sJointFriction:
    def __init__(self, hand):
        from unitree_dex5s_pen_spin.hand.sim.backend import JointFrictionWriter

        self.hand = hand
        self._writer = JointFrictionWriter(hand)
        self.speed = hand.cfg.dex5s_friction_transition_speed
        self.set_friction(
            _configured_joint_values(hand, "friction"),
            _configured_joint_values(hand, "dynamic_friction"),
        )

    def set_friction(self, static, dynamic):
        self.static, self.dynamic = (static.contiguous(), dynamic.contiguous())

    def reset(self, q, env_ids=slice(None)):
        pass

    def apply(self, target, dt):
        self.hand.actuators.target_command.set_position_index(value=target)
        limit = friction_limit(self.hand.data.joint_vel.torch, self.static, self.dynamic, self.speed)
        self._writer.write(limit)
