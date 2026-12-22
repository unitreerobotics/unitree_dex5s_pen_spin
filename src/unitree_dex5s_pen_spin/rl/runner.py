"""Fit the dynamics model and optimize the policy through imagined rollouts."""

import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..tasks.pen_spin.mdp.curriculum import curriculum_progress
from .buffer import ReplayBuffer
from .common import RunningNorm
from .console import TrainingConsole
from .episodes import EpisodeWindow
from .networks import Actor, Critic, FailureHead, WorldModel
from .state import difference


def world_model_scalars(losses, group):
    """Use matching field names for training and held-out environments."""
    return {
        f"{group}/loss": losses["wm_loss"],
        f"{group}/state_loss": losses["state_loss"],
        f"{group}/finger_contact_loss": losses["contact_digit_loss"],
        f"{group}/hand_pen_contact_loss": losses["hand_pen_contact_loss"],
    }


def curriculum_scalars(env):
    return {
        "curriculum/disturbance": curriculum_progress(env, "disturbance_curriculum", 0.0),
        "curriculum/start": curriculum_progress(env, "dex5s_start_curriculum", 0.0),
        "curriculum/off_axis": curriculum_progress(env, "dex5s_off_axis_reset_curriculum", 0.0),
    }


class PenSpinRunner:
    def __init__(self, env, cfg, log_dir=None):
        self.env = env
        self.cfg = cfg
        self.device = env.device
        if torch.distributed.is_initialized():
            raise ValueError("Pen-spin training supports a single process")
        self.obs = env.reset()[0]["policy"]
        from .pen import PenObservations, PenSimReader

        self.history_from_obs = lambda obs: obs[:, None]
        self.reader = PenSimReader(env)
        self.unflatten_memory = self.reader.unflatten_memory
        self.mdp = self.reader.mdp
        self.num_joints = len(self.reader.robot.joint_names)
        self.observations = PenObservations(self.reader)
        initial_context = self.observations.context(
            self.reader.state(), self.reader.memory(), self.observations.auxiliary(), self.reader.xi
        )
        initial_dynamics = self.observations.dynamics(
            self.reader.state(), self.reader.xi, self.observations.disturbance(self.observations.auxiliary())
        )
        self.reader.attach_capture()
        self.actor = Actor(self.obs.shape[-1], self.num_joints).to(self.device)
        # A slow moving average of the actor weights. In-hand world-model recipes find it
        # decisive: the raw weights swing between good and bad policies between checkpoints.
        self.actor_ema = deepcopy(self.actor) if cfg.actor_ema else None
        if self.actor_ema is not None:
            self.actor_ema.eval()
            for parameter in self.actor_ema.parameters():
                parameter.requires_grad_(False)
        contact_dim = self.reader.contact().shape[-1]
        dynamics_dim = initial_dynamics.shape[-1]
        self.dynamics_dim = dynamics_dim
        context_dim = self.observations.context_dim
        self.context_dim = context_dim
        self.contact_dim = contact_dim
        self.hand_pen_contact_names = self.reader.hand_pen_contact_names
        self.hand_pen_contact_dim = len(self.hand_pen_contact_names)
        self.wm = WorldModel(
            dynamics_dim,
            contact_dim,
            cfg.wm_hidden,
            cfg.amp,
            self.num_joints,
            hand_pen_contact_dim=self.hand_pen_contact_dim,
        ).to(self.device)
        # Reserve the original checkpoint slot and initialization sequence. No failure loss is used.
        self.fail_head = FailureHead(context_dim, self.num_joints).to(self.device)
        self.torque_norm = RunningNorm(self.num_joints, eps=1e-3).to(self.device)
        self.critic = Critic(self.observations.critic(initial_context).shape[-1], cfg.amp).to(self.device)
        self.optimizers = {
            name: torch.optim.Adam(module.parameters(), lr=cfg.lr) for name, module in self.modules().items()
        }
        self.optimizers["actor"] = torch.optim.AdamW(
            self.actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0
        )
        self.buffer = ReplayBuffer(cfg.buffer_steps, env.num_envs, self.device, cfg.holdout_fraction)
        self.episodes = EpisodeWindow(cfg.episode_window, env)
        env.pre_reset_callbacks.append(self.episodes.complete)
        self.log_dir = Path(log_dir or cfg.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.wandb_run = None
        if getattr(cfg, "logger", "tensorboard") == "wandb":
            import wandb

            self.wandb_run = wandb.init(
                project=getattr(cfg, "wandb_project", None) or "unitree-dex5s-pen-spin",
                name=self.log_dir.name,
                dir=str(self.log_dir),
                config=cfg.to_dict(),
            )
        self.iteration = 0
        self.sim_steps = 0
        self.wall_offset = 0.0
        self.started_at = time.perf_counter()
        self.env.max_common_steps = cfg.warmup_steps + int(cfg.max_iterations / cfg.utd)
        self._bind_steps()
        self._write_configuration()

    def _bind_steps(self):
        """Keep model compilation independent of task feature compilation."""
        cfg = self.cfg
        gpu = torch.device(self.device).type == "cuda"
        self.step_wm, self.step_actor = self.wm, self.actor
        if gpu and cfg.compile:
            self.step_wm = torch.compile(self.step_wm)
            self.step_actor = torch.compile(self.step_actor)

        def prepare(function):
            if not (gpu and cfg.compile_policy):
                return function
            return torch.compile(function, dynamic=True if cfg.compile_policy_dynamic else None)

        self.task_features = prepare(self.observations.context)
        self.wm_features = prepare(self.observations.dynamics)
        self.reward_step = prepare(self.mdp.rewards)

    def _write_configuration(self):
        from dataclasses import fields, is_dataclass

        import cloudpickle

        def describe(obj):
            if is_dataclass(obj):
                return {item.name: describe(getattr(obj, item.name)) for item in fields(obj)}
            if isinstance(obj, dict):
                return {str(key): describe(val) for key, val in obj.items()}
            if isinstance(obj, (list, tuple)):
                return list(map(describe, obj))
            # Some Isaac Lab callable references are also str subclasses.
            if callable(obj):
                module = getattr(obj, "__module__", "")
                name = getattr(obj, "__qualname__", repr(obj))
                return f"{module}.{name}"
            if obj is None or isinstance(obj, (str, int, float, bool)):
                return obj
            return repr(obj)

        def write(name, value):
            text = json.dumps(value, indent=2)
            (self.log_dir / name).write_text(text)

        write("config.json", self.cfg.to_dict())
        write("context.json", self.reader.context_names)
        write("environment_config.json", describe(self.env.cfg))
        with (self.log_dir / "environment_config.pkl").open("wb") as stream:
            cloudpickle.dump(self.env.cfg, stream)
        layout = {
            "base_terms": self.observations.base_terms,
            "current_terms": {},
            "wm_history": 1,
            "critic_history": 1,
            "wm_input_dim": self.wm.net[0].in_features,
            "critic_input_dim": self.critic.norm.mean.numel(),
            "dynamics_input_dim": self.dynamics_dim,
            "dr_params": [],
            "wm_extra_terms": {
                "control_target": self.num_joints,
                "hand_pen_contact": self.hand_pen_contact_dim,
            },
            "hand_pen_contact_names": self.hand_pen_contact_names,
            "wm_outputs": {
                "state_delta": self.wm.delta_dim,
                "self_or_task_contact": self.contact_dim,
                "hand_pen_contact": self.hand_pen_contact_dim,
            },
            "simulator_context": self.reader.context_names,
        }
        write("input_layout.json", layout)

    def modules(self):
        return {"actor": self.actor, "wm": self.wm, "fail_head": self.fail_head, "critic": self.critic}

    def critic_features(self, context):
        return self.observations.critic(context)

    def advance_memory(self, memory, action, target):
        """Advance task/controller state entirely from the imagined transition."""
        updated = dict(memory, time=memory["time"] + 1)
        updated.update(
            c1=target,
            c2=memory["c1"],
            a1=action,
            a2=memory["a1"],
            age=memory["age"] + 1,
        )
        return updated

    def _record_statistics(self, valid, state, target, auxiliary, labels):
        # Only the training partition can update the world model's statistics.
        rows = valid[: self.buffer.train_end].nonzero(as_tuple=True)[0]
        start = state[rows]
        disturbance = self.observations.disturbance(auxiliary[rows])
        features = self.observations.dynamics(start, self.reader.xi[rows], disturbance)
        self.torque_norm.update(labels["torque"][rows])
        self.wm.norm.update(self.wm.inputs(features, target[rows]))
        self.wm.delta_norm.update(difference(start, labels["physics"][rows]))

    @torch.no_grad()
    def collect(self, steps):
        rewards = []
        for _ in range(steps):
            self.reader.refresh_frame()
            x = self.reader.state()
            hand_pen_contact = self.reader.hand_pen_contact().clone()
            m = self.reader.memory()
            auxiliary = self.observations.auxiliary()
            context = self.observations.context(x, m, auxiliary, self.reader.xi)
            self.actor.norm.update(self.obs[torch.isfinite(self.obs).all(-1)])
            action = self.actor(self.obs)
            if self.cfg.action_noise:
                action = (action + self.cfg.action_noise * torch.randn_like(m["a1"])).clamp(-1, 1)
            obs, reward, terminated, truncated, _ = self.env.step(action)
            # Terminated rows are already reset; their step end was captured before.
            cap, end = self.reader.reward_snapshot, self.reader.step_end
            c, u, next_x = end["processed_action"], end["executed_target"], end["state"]
            flat_memory = self.reader.flatten_memory(m)
            # Exclude an entire row if either snapshot or any model input is corrupt.
            valid = cap["nan"].logical_not()
            inputs = (x, next_x, u, c, self.obs, action, flat_memory, context, hand_pen_contact)
            labels = (cap["physics"], cap["contact"], cap["torque"], cap["hand_pen_contact"])
            for field in (*inputs, *labels):
                valid &= field.isfinite().all(dim=-1)
            self._record_statistics(valid, x, u, auxiliary, cap)
            done = terminated | truncated
            self.buffer.add(
                {
                    "x": x,
                    "x1": cap["physics"],
                    "push": next_x - cap["physics"],
                    "u": u,
                    "c": c,
                    "action": action,
                    "m": flat_memory,
                    "obs": self.obs,
                    "aux": auxiliary,
                    "hand_pen_contact": hand_pen_contact,
                    "hand_pen_contact_next": cap["hand_pen_contact"],
                    "contact": cap["contact"],
                    "torque": cap["torque"],
                    "reward": reward,
                    "done": done,
                    "terminated": terminated,
                    "valid": valid,
                }
            )
            rewards.append(torch.where(valid, reward, 0.0).sum() / valid.sum().clamp_min(1))
            self.obs = obs["policy"]
            self.reader.refresh_frame()
            self.sim_steps += self.env.num_envs
        return {"episode/step_reward": torch.stack(rewards).mean()} if rewards else {}

    def fit_world_model(self, holdout=False):
        c = self.cfg
        window = c.wm_window
        w = self.buffer.sample(
            c.wm_batch,
            window,
            holdout,
            failure_frac=0.0 if holdout else c.wm_failure_frac,
            failure_horizon=c.wm_failure_horizon,
        )
        memory = self.unflatten_memory(w["m"][:, 0])
        auxiliary = w["aux"][:, 0]
        simulator = self.reader.xi[w["env"]]
        x = w["x"][:, 0]
        hand_pen_contact = w["hand_pen_contact"][:, 0]
        hand_pen_losses = []
        losses = []
        state_losses = []
        contact_losses = []
        std = torch.maximum(self.wm.delta_norm.std(), self.wm.error_floor)
        for j in range(window):
            dynamics = self.wm_features(x, simulator, self.observations.disturbance(auxiliary))
            x1, contact, pen_logits = self.step_wm(x, w["u"][:, j], dynamics, hand_pen_contact)
            state_loss = (difference(x1, w["x1"][:, j]) / std).square().mean(-1)
            contact_loss = F.binary_cross_entropy_with_logits(
                contact, w["contact"][:, j], reduction="none"
            ).sum(-1)
            loss = c.final_state_weight * state_loss + c.contact_weight * contact_loss
            pen_loss = F.binary_cross_entropy_with_logits(
                pen_logits, w["hand_pen_contact_next"][:, j], reduction="none"
            ).mean(-1)
            hand_pen_losses.append(pen_loss)
            loss = loss + c.hand_pen_contact_weight * pen_loss
            # Only the rollout start uses measured contact; later inputs stay differentiable.
            hand_pen_contact = pen_logits.sigmoid()
            losses.append(loss)
            state_losses.append(state_loss)
            contact_losses.append(contact_loss)
            tau = self.mdp.pd_torque(x, w["u"][:, j], simulator, limits=memory["limits"])
            self.reward_step(
                x1,
                memory,
                w["action"][:, j],
                w["c"][:, j],
                contact.sigmoid(),
                tau,
                hand_pen_contact=hand_pen_contact,
            )
            memory = self.advance_memory(memory, w["action"][:, j], w["c"][:, j])
            auxiliary = w["aux"][:, min(j + 1, window - 1)]
            x = x1 + w["push"][:, j]
        mask = w["mask"]
        denom = mask.sum().clamp_min(1)
        wm_loss = (torch.stack(losses, 1) * mask).sum() / mask.shape[0]
        state_component = (torch.stack(state_losses, 1) * mask).sum() / denom
        contact_component = (torch.stack(contact_losses, 1) * mask).sum() / denom
        if not holdout:
            self.optimize("wm", wm_loss)
        return {
            "wm_loss": wm_loss.detach(),
            "state_loss": state_component.detach(),
            "contact_digit_loss": contact_component.detach(),
            "hand_pen_contact_loss": ((torch.stack(hand_pen_losses, 1) * mask).sum() / denom).detach(),
        }

    def optimize(self, name, loss):
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {name} loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.modules()[name].parameters(), 1.0)
        if name == "actor":
            nn.utils.clip_grad_value_(self.actor.parameters(), 0.1)
        if not torch.isfinite(norm):
            if name == "actor":
                return norm
            raise FloatingPointError(f"Non-finite {name} gradient")
        optimizer.step()
        return norm

    def lr_at(self, iteration):
        c = self.cfg
        start = c.lr_decay_start or 0
        progress = min(max(iteration - start, 0) / c.lr_decay_iters, 1.0)
        return c.lr * (c.lr_final_ratio + (1 - c.lr_final_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))

    @torch.no_grad()
    def update_actor_ema(self):
        """Blend the updated actor's weights into their moving average.

        Observation statistics are copied rather than averaged, so the averaged weights
        always see the inputs normalized the way the current actor sees them.
        """
        decay = self.cfg.actor_ema
        for averaged, current in zip(self.actor_ema.parameters(), self.actor.parameters()):
            averaged.lerp_(current, 1 - decay)
        for averaged, current in zip(self.actor_ema.buffers(), self.actor.buffers()):
            averaged.copy_(current)

    def sample_starts(self):
        batch = self.buffer.starts(self.cfg.pi_batch)
        if "sim_context" not in batch:
            batch["sim_context"] = self.reader.xi[batch["env"]]
        return batch

    def policy_update(self):
        c = self.cfg
        w = self.sample_starts()
        x = w["x"]
        hand_pen_contact = w["hand_pen_contact"]
        m = self.unflatten_memory(w["m"])
        history = self.history_from_obs(w["obs"])
        auxiliary = w["aux"]
        simulator = w["sim_context"]
        bias = self.reader.env.encoder_bias[w["env"]]
        horizon = c.horizon
        frozen = (self.wm, self.fail_head, self.critic)
        for mod in frozen:
            mod.requires_grad_(False)
        xs = []
        rewards = []
        continues = []
        survival = x.new_ones(x.shape[0])
        objective = x.new_zeros(x.shape[0])
        # These quantities are constant for this update; keep them out of the
        # recurrent loop to avoid repeating host work and Python-side control flow.
        gamma_powers = [c.gamma**t for t in range(horizon + 1)]
        try:
            for t in range(horizon):
                context = self.task_features(x, m, auxiliary, simulator)
                xs.append(self.critic_features(context))
                a = self.step_actor(self.mdp.flatten_history(history))
                target, u = self.mdp.control_target(a, m, bias)
                x1, contact, pen_logits = self.step_wm(
                    x,
                    u,
                    self.wm_features(x, simulator, self.observations.disturbance(auxiliary)),
                    hand_pen_contact,
                )
                hand_pen_contact = pen_logits.sigmoid()
                tau = self.mdp.pd_torque(x, u, simulator, limits=m["limits"])
                r, _ = self.reward_step(
                    x1,
                    m,
                    a,
                    target,
                    contact.sigmoid(),
                    tau,
                    hand_pen_contact=hand_pen_contact,
                )
                # Original termination reads the PRE-reward counter.
                d = self.mdp.termination(x1, m, contact.sigmoid())
                reference_end = (m["time"] + 1 >= m["end"] - m["start"]).squeeze(-1)
                d = torch.where(reference_end, 1.0, d)
                # Preserve the reference RNG stream before sampling the next sensor errors.
                torch.randn(x.shape[0], 4, device=x.device)
                next_memory = self.advance_memory(m, a, target)
                if self.mdp.has_ground_contact:
                    self.mdp.advance_ground_contact(next_memory, contact.sigmoid())
                # A timeout is not a physical termination; the critic bootstraps it.
                objective = objective + gamma_powers[t] * survival * r
                survival = survival * (1 - d)
                rewards.append(r.detach())
                continues.append((1 - d).detach())
                updated = next_memory
                # Preserve the baseline RNG sequence before sampling the next action.
                torch.rand(x.shape[0], 1, device=x.device)
                torch.randn(x.shape[0], 3, device=x.device)
                torch.rand(x.shape[0], 1, device=x.device)
                x = x1
                m = updated
                observation = self.mdp.policy_observation(x, m, auxiliary)
                history = torch.cat((history[:, 1:], observation[:, None]), 1)
            context = self.task_features(x, m, auxiliary, simulator)
            final = self.critic_features(context)
            bootstrap = self.critic(final)
            if c.value_max:
                bootstrap = bootstrap.clamp(max=c.value_max)
            xs.append(final)
            objective = objective + (c.gamma**horizon) * survival * bootstrap
            actor_loss = -objective.mean()
            actor_grad_norm = self.optimize("actor", actor_loss)
            if self.actor_ema is not None and torch.isfinite(actor_grad_norm):
                self.update_actor_ema()
        finally:
            for mod in frozen:
                mod.requires_grad_(True)
        inputs = torch.stack(xs).detach()
        rs = torch.stack(rewards)
        cs = torch.stack(continues)
        with torch.no_grad():
            self.critic.norm.update(inputs)
            values = self.critic(inputs)
            if c.value_max:
                values = values.clamp(max=c.value_max)
            ret = values[-1]
            targets = []
            for t in reversed(range(horizon)):
                ret = rs[t] + c.gamma * cs[t] * ((1 - c.lam) * values[t + 1] + c.lam * ret)
                targets.append(ret)
            targets = torch.stack(targets[::-1])
            if c.value_max:
                targets = targets.clamp(max=c.value_max)
        features = inputs[:-1].flatten(0, 1)
        targets = targets.flatten()
        count = features.shape[0]
        minibatch = count // c.critic_minibatches
        for _ in range(c.critic_epochs):
            permutation = torch.randperm(count, device=self.device)
            for i in range(c.critic_minibatches):
                ids = permutation[i * minibatch : (i + 1) * minibatch]
                critic_loss = (self.critic(features[ids]) - targets[ids]).square().mean()
                self.optimize("critic", critic_loss)
        return {
            "policy/actor_loss": actor_loss.detach(),
            "policy/critic_loss": critic_loss.detach(),
            "policy/actor_grad_norm": actor_grad_norm.detach(),
            "policy/imagined_reward": rs.mean(),
            "policy/imagined_survival": survival.detach().mean(),
        }

    def learn(self):
        self.terminal = TrainingConsole(
            task=self.cfg.task,
            max_iterations=self.cfg.max_iterations,
            num_envs=self.env.num_envs,
        )
        try:
            self.terminal.start(
                iteration=self.iteration,
                sim_steps=self.sim_steps,
                wall_seconds=self.wall_offset + time.perf_counter() - self.started_at,
            )
            self._learn()
            self.terminal.finish()
        except KeyboardInterrupt:
            self.terminal.status("Interrupted; saving checkpoint...")
            raise
        finally:
            self.terminal.close()

    def _learn(self):
        start_iteration = self.iteration
        self.collect(max(self.cfg.warmup_steps, self.cfg.wm_window))
        self.terminal.status(f"Replay buffer: {self.buffer.size:,}/{self.buffer.capacity:,} steps")
        step_acc = 0.0
        for it in range(self.iteration, self.cfg.max_iterations):
            iteration_start = time.perf_counter()
            if self.cfg.compile and it == start_iteration:
                self.terminal.status("Compiling world model (one-off, slow on first run)")
            self.iteration = it

            lr = self.lr_at(it)
            for optimizer in self.optimizers.values():
                for group in optimizer.param_groups:
                    group["lr"] = lr
            step_acc += 1.0 / self.cfg.utd
            collect_steps = int(step_acc)
            step_acc -= collect_steps
            collect_start = time.perf_counter()
            stats = self.collect(collect_steps)
            collect_time = time.perf_counter() - collect_start
            learn_start = time.perf_counter()
            for _ in range(self.cfg.wm_batches):
                losses = self.fit_world_model()
            stats.update(world_model_scalars(losses, "wm"))
            if it >= self.cfg.wm_only_iters:
                if (self.cfg.compile or self.cfg.compile_policy) and it == max(
                    start_iteration, self.cfg.wm_only_iters
                ):
                    self.terminal.status("Compiling policy update (one-off, slow on first run)")
                stats.update(self.policy_update())
            learn_time = time.perf_counter() - learn_start
            final = it + 1 == self.cfg.max_iterations
            scheduled = it % self.cfg.log_interval == 0
            emit = scheduled or final
            # Keep holdout sampling on its original clock to preserve the RNG stream.
            if scheduled and self.cfg.holdout_fraction:
                with torch.no_grad():
                    stats.update(world_model_scalars(self.fit_world_model(True), "holdout"))
            scalar = None
            if emit or self.terminal.needs_metrics:
                stats.update(self.episodes.summary())
                stats["training/lr"] = lr
                stats["training/sim_steps"] = self.sim_steps
                if emit:
                    stats.update(curriculum_scalars(self.env))
                scalar = {name: float(value) for name, value in stats.items()}
                if emit:
                    self.log_scalars(scalar, it + 1)
            self.terminal.advance(
                it + 1,
                sim_steps=self.sim_steps,
                iter_sim_steps=collect_steps * self.env.num_envs,
                collect_time=collect_time,
                learn_time=learn_time,
                iteration_time=time.perf_counter() - iteration_start,
                stats=scalar,
                emit=emit,
                status="World-model warmup" if it < self.cfg.wm_only_iters else "Training",
            )
            if (it + 1) % self.cfg.save_interval == 0:
                self.save(self.log_dir / f"model_{it + 1}.pt", it + 1)
        self.save(self.log_dir / "model_final.pt", self.cfg.max_iterations)

    def save(self, path, next_iteration=None):
        if hasattr(self.env, "dex5s_starts"):
            (self.log_dir / "start_sampling.json").write_text(
                json.dumps(self.env.dex5s_starts.summary(), indent=2) + "\n"
            )
        if hasattr(self.env, "dex5s_low_torsion_worlds"):
            from unitree_dex5s_pen_spin.backend.runtime import shape_field

            mask = self.env.dex5s_low_torsion_worlds
            hand = self.env.scene["robot"]
            mu = shape_field(self.env, hand, "shape_material_mu_torsional")
            quantiles = mu.new_tensor([0, 0.05, 0.5, 0.95, 1])
            report = {"low_world_fraction": mask.float().mean().item()}
            for name, selected in (("low", mask), ("original", ~mask)):
                values = mu[selected]
                values = values[values > 0]
                report[name + "_quantiles_m"] = values.quantile(quantiles).tolist() if values.numel() else []
            (self.log_dir / "torsion_sampling.json").write_text(json.dumps(report, indent=2) + "\n")
        state = {
            "format_version": 4,
            "simulation_backend": "isaaclab3-newton-mjwarp",
            "reference_signature": getattr(self.mdp, "reference_signature", None),
            "reference_contact_signature": getattr(self.mdp, "reference_contact_signature", None),
            "torque_norm": self.torque_norm.state_dict(),
            "config": self.cfg.to_dict(),
            "iteration": self.iteration if next_iteration is None else next_iteration,
            "sim_steps": self.sim_steps,
            "context_dim": self.context_dim,
            "contact_dim": self.contact_dim,
            "hand_pen_contact_dim": self.hand_pen_contact_dim,
            "hand_pen_contact_names": self.hand_pen_contact_names,
            "modules": {k: v.state_dict() for k, v in self.modules().items()},
            "actor_ema": self.actor_ema.state_dict() if self.actor_ema is not None else None,
            "optimizers": {k: v.state_dict() for k, v in self.optimizers.items()},
            "context_names": self.reader.context_names,
            "joint_names": list(self.reader.robot.joint_names),
            "wall_seconds": self.wall_offset + time.perf_counter() - self.started_at,
            "common_step": self.env.common_step_counter,
            "curriculum_scales": {},
            "cuda_rng": torch.cuda.get_rng_state_all() if str(self.device).startswith("cuda") else None,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)
        if hasattr(self, "terminal"):
            self.terminal.saved(path)

    def log_scalars(self, scalars, step):
        for key, value in scalars.items():
            self.writer.add_scalar(key, value, step)
        if self.wandb_run is not None:
            self.wandb_run.log(scalars, step=step)

    def close(self):
        if hasattr(self, "terminal"):
            self.terminal.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
        self.writer.close()
        self.env.pre_reset_callbacks.remove(self.episodes.complete)
        self.reader.detach_capture()
