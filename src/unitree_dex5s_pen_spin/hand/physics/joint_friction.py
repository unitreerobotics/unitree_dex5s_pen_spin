"""Per-world identified dry/viscous friction with typed randomization parameters."""

import math

import torch

from unitree_dex5s_pen_spin.hand.sim.assets.dex5s_friction import (
    Dex5sJointFriction,
    _configured_joint_values,
    friction_limit,
)


def joint_friction_randomization_ranges(cfg):
    ranges = []
    for name in ("dry_scale_range", "viscous_scale_range"):
        value = getattr(cfg, name)
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)
            or not 0 < value[0] <= 1 <= value[1]
        ):
            raise ValueError(f"{name} requires finite 0 < lower <= 1 <= upper")
        ranges.append(tuple(value))
    return tuple(ranges)


class Dex5sJointFrictionRandomization:
    """Reset-time per-world/per-joint multipliers, always applied to immutable nominal values.

    Static and dynamic dry torque share one multiplier, preserving static >= dynamic and their ratio.
    Passive viscous damping gets an independent multiplier; actuator PD damping is untouched.
    """

    def __init__(self, hand, model, cfg, generator=None):
        if not isinstance(model, Dex5sJointFriction):
            raise ValueError("Joint friction randomization requires Dex5sJointFriction")
        self.hand, self.model, self.generator = (hand, model, generator)
        self.dry_range, self.viscous_range = joint_friction_randomization_ranges(cfg)
        self.nominal_static = _configured_joint_values(hand, "friction")
        self.nominal_dynamic = _configured_joint_values(hand, "dynamic_friction")
        self.nominal_viscous = _configured_joint_values(hand, "viscous_friction")
        self.static, self.dynamic = (
            self.nominal_static.clone(),
            self.nominal_dynamic.clone(),
        )
        self.viscous = self.nominal_viscous.clone()
        self.dry_scale = torch.ones_like(self.static)
        self.viscous_scale = torch.ones_like(self.static)

    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.hand.device, dtype=torch.long)
        if not ids.numel():
            return
        shape = (len(ids), self.static.shape[1])
        for scale, bounds in (
            (self.dry_scale, self.dry_range),
            (self.viscous_scale, self.viscous_range),
        ):
            lo, hi = bounds
            scale[ids] = lo + (hi - lo) * torch.rand(shape, device=self.hand.device, generator=self.generator)
        self.static[ids] = self.nominal_static[ids] * self.dry_scale[ids]
        self.dynamic[ids] = self.nominal_dynamic[ids] * self.dry_scale[ids]
        self.viscous[ids] = self.nominal_viscous[ids] * self.viscous_scale[ids]
        self.model.set_friction(self.static, self.dynamic)
        initial = friction_limit(
            self.hand.data.joint_vel.torch[ids],
            self.static[ids],
            self.dynamic[ids],
            self.model.speed,
        )
        self.hand.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=initial.contiguous(),
            joint_viscous_friction_coeff=self.viscous[ids].contiguous(),
            env_ids=ids,
        )
