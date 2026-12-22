"""Isaac Lab ManagerBasedRLEnv with terminal-state hooks for SuperMimic.

Each step runs: physics -> termination -> reward -> metrics -> disturbances ->
reset -> forward -> command -> observation. Terminated rows are reset inside
the step; readers that need their terminal state register step hooks.
"""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventManager, ManagerBase

from .events import resolve_env_ids
from .runtime import PhysicsBridge


class MetricsManager(ManagerBase):
    def __init__(self, cfg, env):
        self._terms = {}
        self.values = {}
        self.sums = {}
        self.maxima = {}
        self.substeps = {}
        self._substep_count = 0
        super().__init__(cfg or {"_unused": None}, env)
        self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def active_terms(self):
        return list(self._terms)

    def _prepare_terms(self):
        for name, cfg in self.cfg.items():
            if cfg is None:
                continue
            self._resolve_common_term_cfg(name, cfg, min_argc=1)
            self._terms[name] = cfg
            if cfg.reduce not in ("mean", "sum", "max", "last"):
                raise ValueError(f"Unsupported metric reduction: {cfg.reduce}")
            self.sums[name] = torch.zeros(self.num_envs, device=self.device)
            self.values[name] = torch.zeros_like(self.sums[name])
            if cfg.reduce == "max":
                self.maxima[name] = torch.full_like(self.sums[name], -torch.inf)
            if cfg.per_substep:
                self.substeps[name] = torch.zeros_like(self.sums[name])

    def compute_substep(self):
        if not self.substeps:
            return
        for name, total in self.substeps.items():
            cfg = self._terms[name]
            total += cfg.func(self._env, **cfg.params)
        self._substep_count += 1

    def compute(self):
        self._step_count += 1
        for name, cfg in self._terms.items():
            if cfg.per_substep:
                if not self._substep_count:
                    continue
                value = self.substeps[name] / self._substep_count
                self.substeps[name].zero_()
            else:
                value = cfg.func(self._env, **cfg.params)
            self.values[name] = value
            self.sums[name] += value
            if cfg.reduce == "max":
                self.maxima[name] = torch.maximum(self.maxima[name], value)
        self._substep_count = 0

    def reset(self, env_ids=None):
        ids = resolve_env_ids(self._env, env_ids)
        result = {}
        for name, total in self.sums.items():
            reduction = self._terms[name].reduce
            if reduction == "last":
                value = self.values[name][ids]
            elif reduction == "max":
                value = self.maxima[name][ids]
            elif reduction == "sum":
                value = total[ids]
            else:
                value = total[ids] / self._step_count[ids].clamp_min(1)
            result["Episode_Metrics/" + name] = value.mean()
            total[ids] = 0
            if name in self.maxima:
                self.maxima[name][ids] = -torch.inf
            if name in self.substeps:
                self.substeps[name][ids] = 0
            func = self._terms[name].func
            if hasattr(func, "reset"):
                func.reset(ids)
        self._step_count[ids] = 0
        return result

    def get_active_iterable_terms(self, env_idx):
        return [(name, [float(value[env_idx])]) for name, value in self.values.items()]


class DexManagerBasedRLEnv(ManagerBasedRLEnv):
    physics_bridge_type = PhysicsBridge

    def __init__(self, cfg, device=None, **kwargs):
        if device is not None:
            cfg.sim.device = device
        self.max_common_steps = 1
        self._task_events = cfg.events
        cfg.events = type(cfg.events)({"_deferred": None})
        super().__init__(cfg, **kwargs)

    def load_managers(self):
        self.post_physics_callbacks = []
        self._physics_bridge = self.physics_bridge_type(self)
        # Per-joint encoder offsets of the robot: the hardware reports q + bias. DR
        # samples them; observations add and position targets subtract them.
        self.encoder_bias = torch.zeros(self.num_envs, self.scene["robot"].num_joints, device=self.device)
        self._setup_robot_dynamics()
        self.cfg.events = self._task_events
        self.event_manager = EventManager(self.cfg.events, self)
        super().load_managers()
        # The action manager keeps one raw-action history; second-difference
        # penalties also need its predecessor.
        self.prev_prev_action = torch.zeros_like(self.action_manager.prev_action)
        # Step hooks for readers that need state a reset would discard. Reward
        # callbacks run right after the rewards; pre-reset callbacks receive the
        # rows about to reset, after the step/interval events have been applied.
        self.reward_callbacks = []
        self.pre_reset_callbacks = []
        self.metrics_manager = MetricsManager(self.cfg.metrics, self)
        self._physics_bridge.apply_model_changes()
        # Force full per-substep action writes, matching the source controller.
        self._physics_handles_decimation = False
        self.sim.backend_manager.set_decimation(1)

    def _reset_idx(self, env_ids):
        ids = resolve_env_ids(self, env_ids)
        self.curriculum_manager.compute(env_ids=ids)
        self.scene.reset(ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset", env_ids=ids, global_env_step_count=self._sim_step_counter // self.cfg.decimation
            )
        self.extras["log"] = {}
        # Metrics reset between rewards and curriculum.
        for manager in (
            self.observation_manager,
            self.action_manager,
            self.reward_manager,
            self.metrics_manager,
            self.curriculum_manager,
            self.command_manager,
            self.event_manager,
            self.termination_manager,
            self.recorder_manager,
        ):
            self.extras["log"].update(manager.reset(ids))
        self.episode_length_buf[ids] = 0
        if hasattr(self, "prev_prev_action"):
            self.prev_prev_action[ids] = 0

    def reset(self, *, seed=None, env_ids=None, options=None):
        """Reset the selected environments (default: all) and observe every row.

        As in Isaac Lab, the observation pass advances every row's history.
        Terminated rows are reset inside :meth:`step`, which observes once.
        """
        ids = resolve_env_ids(self, env_ids)
        if seed is not None:
            self.seed(seed)
        self._reset_idx(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self._physics_bridge.forward()
        self.scene.update(0.0)
        # Native CommandTerm.reset resamples but does not advance the selected
        # task state. The source advances exactly the reset rows once at dt=0.
        for term in self.command_manager._terms.values():
            term._update_metrics()
            expired = ids[term.time_left[ids] <= 0.0]
            if len(expired):
                term._resample(expired)
            term._update_command(ids)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.extras

    def step(self, action):
        self.extras["log"] = {}
        self.prev_prev_action.copy_(self.action_manager.prev_action)
        self.action_manager.process_action(action.to(self.device))
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            self.metrics_manager.compute_substep()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        for callback in self.post_physics_callbacks:
            callback()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated.clone()
        self.reset_time_outs = self.termination_manager.time_outs.clone()
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        for callback in self.reward_callbacks:
            callback()
        self.metrics_manager.compute()
        for mode in ("step", "interval"):
            if mode in self.event_manager.available_modes:
                self.event_manager.apply(mode=mode, dt=self.step_dt)
        ids = self.reset_buf.nonzero(as_tuple=True)[0]
        for callback in self.pre_reset_callbacks:
            callback(ids)
        if ids.numel():
            self._reset_idx(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self._physics_bridge.forward()
        self.scene.update(0.0)
        # Reset rows start their command timeline here instead of advancing it.
        command_dt = self.step_dt
        if ids.numel():
            command_dt = torch.full((self.num_envs,), self.step_dt, device=self.device)
            command_dt[ids] = 0.0
        self.command_manager.compute(command_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras
