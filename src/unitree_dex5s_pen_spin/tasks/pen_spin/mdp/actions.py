"""Filter joint residuals and model short interruptions in command delivery."""

from __future__ import annotations

import torch
from isaaclab.utils import configclass

from unitree_dex5s_pen_spin.backend.actions import BaseAction, BaseActionCfg

from .curriculum import curriculum_progress
from .transitions import filtered_residual, freeze_duration


class RandomJointFreeze:
    """Hold a random set of joints for a sampled number of control steps."""

    def _init_action_mask(self):
        self._mask_remaining = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._mask_active = torch.zeros_like(self._mask_remaining, dtype=torch.bool)
        self._mask_dofs = torch.zeros_like(self._raw_actions, dtype=torch.bool)

    def _reset_action_mask(self, env_ids):
        self._mask_active[env_ids] = False
        self._mask_remaining[env_ids] = 0
        self._mask_dofs[env_ids] = False

    def _mask_prob_eff(self) -> float:
        term = self.cfg.mask_curriculum_term
        return self.cfg.mask_prob * (curriculum_progress(self._env, term, 0.0) if term else 1.0)

    def _mask_duration_max_eff(self) -> int:
        term = self.cfg.mask_curriculum_term
        progress = curriculum_progress(self._env, term) if term else 1.0
        return freeze_duration(self.cfg.mask_duration_min, self.cfg.mask_duration_max, progress)

    def _update_action_mask(self):
        # Expiring rows must receive one fresh target before another freeze.
        eligible = ~self._mask_active
        self._mask_remaining.sub_(self._mask_active.long())
        self._mask_active.copy_(self._mask_remaining > 0)
        self._mask_dofs.logical_and_(self._mask_active[:, None])

        starts = eligible & (torch.rand(self.num_envs, device=self.device) < self._mask_prob_eff())
        rows = starts.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return

        count = min(self.action_dim, int(self.cfg.mask_num_dofs))
        keys = torch.rand(rows.numel(), self.action_dim, device=self.device)
        joints = keys.topk(count, dim=1).indices
        self._mask_dofs[rows[:, None], joints] = True
        self._mask_remaining[rows] = torch.randint(
            self.cfg.mask_duration_min, self._mask_duration_max_eff() + 1, rows.shape, device=self.device
        )
        self._mask_active[rows] = True


class ResidualFilteredAction(RandomJointFreeze, BaseAction):
    """Add an exponentially smoothed policy correction to the motion reference."""

    def __init__(self, cfg: ResidualFilteredActionCfg, env):
        super().__init__(cfg, env)
        self._motion = env.command_manager.get_term(cfg.command_name)
        names = tuple(self._joint_names)
        if names != tuple(self._motion.joint_names):
            raise ValueError("Action joint order must match the reference motion")
        if cfg.offset != 0 or cfg.clip is not None:
            raise ValueError(
                "Residual actions require zero offset and clip=None. Use residual_clip for limits."
            )
        if not 0 <= cfg.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if cfg.mask_prob:
            if not 0 <= cfg.mask_prob <= 1 or cfg.mask_num_dofs < 1:
                raise ValueError("Expected mask_prob in [0, 1] and mask_num_dofs >= 1")
            if not 1 <= cfg.mask_duration_min <= cfg.mask_duration_max:
                raise ValueError("Expected 1 <= mask_duration_min <= mask_duration_max")
            self._init_action_mask()

        self._targets = torch.zeros_like(self._raw_actions)
        self._has_target = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    @property
    def processed_action(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions.copy_(actions)
        self._processed_actions.copy_(
            filtered_residual(
                actions, self._processed_actions, self.cfg.alpha, self._scale, self.cfg.residual_clip
            )
        )
        target = self._motion.joint_pos + self._processed_actions - self._env.encoder_bias[:, self._joint_ids]
        if self.cfg.mask_prob:
            self._update_action_mask()
            frozen = self._mask_dofs & self._has_target[:, None]
            target = torch.where(frozen, self._targets, target)
        self._targets.copy_(target)
        self._has_target.fill_(True)

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(target=self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self._processed_actions[rows] = 0
        self._targets[rows] = 0
        self._has_target[rows] = False
        if self.cfg.mask_prob:
            self._reset_action_mask(rows)


@configclass
class ResidualFilteredActionCfg(BaseActionCfg):
    class_type: str = "unitree_dex5s_pen_spin.tasks.pen_spin.mdp.actions:ResidualFilteredAction"
    command_name: str = "motion"
    scale: float | dict[str, float] = 0.5
    residual_clip: tuple[float, float] | None = (-0.6, 0.6)
    alpha: float = 0.3
    mask_prob: float = 0.06
    mask_num_dofs: int = 3
    mask_duration_min: int = 1
    mask_duration_max: int = 5
    mask_curriculum_term: str | None = "disturbance_curriculum"

    def build(self, env):
        return ResidualFilteredAction(self, env)
