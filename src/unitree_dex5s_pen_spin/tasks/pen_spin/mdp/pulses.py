"""Intermittent external forces with independent clocks for the pen and fingertips."""

import math

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, sample_uniform

from unitree_dex5s_pen_spin.backend.terms import SceneEntityCfg

from .curriculum import curriculum_progress

_OBJECT = SceneEntityCfg("object")


def _direction(device, *shape):
    vectors = torch.randn(*shape, 3, device=device)
    return torch.nn.functional.normalize(vectors, dim=-1, eps=1e-6)


def _draw(bounds, device, *shape):
    low, high = bounds
    return torch.rand(*shape, device=device) * (high - low) + low


class _Bodies:
    """Resolve a selection once and read current inertial properties on demand."""

    def __init__(self, env, selection, *, fingertips=False):
        self.asset = env.scene[selection.name]
        ids = selection.body_ids
        if fingertips:
            if isinstance(ids, slice):
                ids = range(len(self.asset.body_names))[ids]
            ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
            self.names = [self.asset.body_names[i] for i in ids]
        self.ids = ids
        self.gravity = math.hypot(*env.sim.cfg.gravity)

    def mass(self):
        return self.asset.data.body_mass.torch[:, self.ids, None]

    def torque(self, acceleration, rows=slice(None)):
        """Resolve acceleration in the link frame before applying the inertia tensor."""
        data = self.asset.data
        orientation = data.body_link_quat_w.torch[rows][:, self.ids]
        local = quat_apply_inverse(orientation, acceleration)
        inertia = data.body_inertia.torch[rows][:, self.ids].reshape(*local.shape, 3)
        return quat_apply(orientation, (inertia @ local.unsqueeze(-1)).squeeze(-1))

    def apply(self, force, torque):
        self.asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=force, torques=torque, body_ids=self.ids, is_global=True
        )


class PenWrench(ManagerTermBase):
    """Alternate quiet intervals with impulses that decay over the active phase."""

    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        self._pen = _Bodies(env, cfg.params.get("asset_cfg", _OBJECT))
        ids = self._pen.ids
        count = len(ids) if isinstance(ids, (list, tuple)) else self._pen.asset.num_bodies
        self._force = torch.zeros(env.num_envs, count, 3, device=env.device)
        self._torque = torch.zeros_like(self._force)
        self._remaining = torch.zeros(env.num_envs, device=env.device)
        self._phase_active = torch.zeros_like(self._remaining, dtype=torch.bool)
        self._decay = torch.ones_like(self._remaining)

    def reset(self, env_ids=None) -> None:
        self._phase_active[env_ids] = False
        self._remaining[env_ids] = 0
        self._force[env_ids] = 0
        self._torque[env_ids] = 0
        self._decay[env_ids] = 1

    def _start(self, rows, gain, grav_mult_range, angular_accel, duration, decay_to_frac, dt):
        count = rows.numel()
        bodies = self._force.shape[1]
        direction = _direction(self.device, count, bodies)
        magnitude = _draw(grav_mult_range, self.device, count, 1, 1)
        weight = self._pen.mass()[rows] * self._pen.gravity
        self._force[rows] = direction * (magnitude * gain * weight)

        intensity = magnitude / max(grav_mult_range[1], 1e-6)
        acceleration = _direction(self.device, count, bodies) * (intensity * (angular_accel * gain))
        self._torque[rows] = self._pen.torque(acceleration, rows)
        lifetime = sample_uniform(*duration, count, self.device)
        self._remaining[rows] = lifetime
        self._decay[rows] = decay_to_frac ** (dt / lifetime.clamp_min(dt))
        self._phase_active[rows] = True

    def __call__(
        self,
        env,
        env_ids,
        *,
        grav_mult_range: tuple[float, float],
        angular_accel: float,
        active_s_range: tuple[float, float],
        silence_s_range: tuple[float, float],
        decay_to_frac: float,
        warmup_time_s: float,
        curriculum_term: str,
        asset_cfg: SceneEntityCfg = _OBJECT,
    ) -> None:
        dt = env.step_dt
        ready = env.episode_length_buf * dt >= warmup_time_s
        self._remaining.sub_(ready * dt)
        attenuation = torch.where(ready & self._phase_active, self._decay, 1.0)
        self._force.mul_(attenuation[:, None, None])
        self._torque.mul_(attenuation[:, None, None])

        # Determine both sets before switching any clocks to the other phase.
        expired = ready & (self._remaining <= 0)
        start = (expired & ~self._phase_active).nonzero(as_tuple=True)[0]
        stop = (expired & self._phase_active).nonzero(as_tuple=True)[0]
        if start.numel():
            gain = curriculum_progress(env, curriculum_term, 0.0)
            self._start(start, gain, grav_mult_range, angular_accel, active_s_range, decay_to_frac, dt)
        if stop.numel():
            self.reset(stop)
            self._remaining[stop] = sample_uniform(*silence_s_range, stop.numel(), self.device)

        gate = ready[:, None, None]
        self._pen.apply(self._force * gate, self._torque * gate)


class FingertipForce(ManagerTermBase):
    """Apply constant wrenches from randomly offset pushes, timed per fingertip."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        self._tips = _Bodies(env, params["asset_cfg"], fingertips=True)
        self._dt = env.step_dt
        self._cooldown_s = params["cooldown_s"]
        # Preserve the initial per-environment draw in the seeded event stream.
        sample_uniform(*self._cooldown_s, (self.num_envs,), self.device)
        self._scale = self._body_scale(params.get("force_scale"), "force_scale")
        offset = self._body_scale(params.get("offset_radius_scale"), "offset_radius_scale")
        self._radius = self._compute_link_radius(env) * offset
        self._duration = torch.zeros(self.num_envs, len(self._tips.ids), device=self.device)
        self._cooldown = torch.zeros_like(self._duration)
        self._active = torch.zeros_like(self._duration, dtype=torch.bool)
        self._force = torch.zeros(*self._duration.shape, 3, device=self.device)
        self._torque = torch.zeros_like(self._force)

    def _body_scale(self, scales, name) -> torch.Tensor:
        scales = {} if scales is None else scales
        unknown = set(scales).difference(self._tips.names)
        if unknown:
            raise ValueError(f"Unknown body names in {name}: {sorted(unknown)}")
        values = [float(scales.get(body, 1.0)) for body in self._tips.names]
        if any(value < 0 or not math.isfinite(value) for value in values):
            raise ValueError(f"{name} must contain finite nonnegative scales")
        return torch.tensor(values, device=self.device)

    def _compute_link_radius(self, env):
        bridge = env._physics_bridge
        model = bridge.solver.mj_model
        mapping = bridge.wrench_body_ids["robot"]
        radii = []
        for tip in self._tips.ids:
            bounds = model.geom_rbound[model.geom_bodyid == mapping[tip]]
            radii.append(float(bounds.max()) if len(bounds) else 0.0)
        return torch.tensor(radii, device=self.device)

    def reset(self, env_ids=None) -> None:
        self._force[env_ids] = 0
        self._torque[env_ids] = 0
        self._duration[env_ids] = 0
        self._active[env_ids] = False
        self._cooldown[env_ids] = torch.rand_like(self._cooldown[env_ids]) * self._cooldown_s[1]

    def _start(self, rows, tips, gain, grav_mult_range, duration_s, cooldown_s):
        count = rows.numel()
        direction = _direction(self.device, count)
        strength = _draw(grav_mult_range, self.device, count, 1) * gain
        weights = self._tips.mass()[rows, tips] * self._tips.gravity
        force = direction * strength * weights * self._scale[tips, None]

        # Cube-root sampling gives uniform density throughout each sphere.
        offset = _direction(self.device, count)
        fraction = torch.rand(count, 1, device=self.device).pow(1 / 3)
        offset *= fraction * self._radius[tips, None]
        orientation = self._tips.asset.data.body_com_quat_w.torch[:, self._tips.ids][rows, tips]
        lever = quat_apply(orientation, offset)
        self._force[rows, tips] = force
        self._torque[rows, tips] = torch.linalg.cross(lever, force)
        self._duration[rows, tips] = _draw(duration_s, self.device, count)
        self._cooldown[rows, tips] = _draw(cooldown_s, self.device, count)
        self._active[rows, tips] = True

    def __call__(
        self,
        env,
        env_ids,
        *,
        grav_mult_range: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
        force_scale: dict[str, float] | None = None,
        offset_radius_scale: dict[str, float] | None = None,
        curriculum_term: str | None = None,
    ) -> None:
        self._duration.sub_(self._active * self._dt)
        expired = self._active & (self._duration <= 0)
        rows, tips = expired.nonzero(as_tuple=True)
        if rows.numel():
            self._active[rows, tips] = False
            self._duration[rows, tips] = 0
            self._force[rows, tips] = 0
            self._torque[rows, tips] = 0
            self._cooldown[rows, tips] = _draw(cooldown_s, self.device, rows.numel())

        self._cooldown.sub_((~self._active) * self._dt)
        rows, tips = ((~self._active) & (self._cooldown <= 0)).nonzero(as_tuple=True)
        if rows.numel():
            gain = 1.0 if curriculum_term is None else curriculum_progress(env, curriculum_term, 0.0)
            self._start(rows, tips, gain, grav_mult_range, duration_s, cooldown_s)
        self._tips.apply(self._force, self._torque)
