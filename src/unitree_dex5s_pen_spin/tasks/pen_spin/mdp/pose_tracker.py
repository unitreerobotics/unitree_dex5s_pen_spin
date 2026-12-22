"""Simulate camera calibration error, latency and missed pen detections."""

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.buffers import CircularBuffer
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_from_angle_axis,
    quat_mul,
    quat_unique,
)

from .observations import encode_pen_pose, pen_pose_in_palm
from .transitions import dropout_step, uniform_pose_noise


class PoseTrackerObs(ManagerTermBase):
    """Keep a history of noisy measurements and a read position per environment."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        self.command_name = params["command_name"]
        self.robot_cfg = params["robot_cfg"]
        self.object_cfg = params["object_cfg"]
        self.bias_pos_range_m = params["bias_pos_range_m"]
        self.bias_rot_range_rad = params["bias_rot_range_rad"]
        self.jitter_pos_range_m = params["jitter_pos_range_m"]
        self.jitter_rot_range_rad = params["jitter_rot_range_rad"]

        self.delay_min, self.delay_max = map(int, params["delay_ticks"])
        self.dropout_prob = params["dropout_prob"]
        self.dropout_continue_prob = params["dropout_continue_prob"]
        self.max_dropout_ticks = int(params["max_dropout_ticks"])
        if not 0 <= self.delay_min <= self.delay_max:
            raise ValueError("delay_ticks must be a nonnegative, ordered pair")
        if self.max_dropout_ticks < 0:
            raise ValueError("max_dropout_ticks must be nonnegative")
        for name in ("dropout_prob", "dropout_continue_prob"):
            if params.get(name) is not None and not 0 <= params[name] <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

        capacity = self.delay_max + self.max_dropout_ticks + 1
        self._history = CircularBuffer(capacity, self.num_envs, self.device)
        self._age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._misses = torch.zeros_like(self._age)
        self._dropped = torch.zeros_like(self._age, dtype=torch.bool)
        self._bias_pos = torch.empty(self.num_envs, 3, device=self.device)
        self._bias_quat = torch.empty(self.num_envs, 4, device=self.device)
        self._draw_bias(slice(None))

    def _draw_bias(self, ids) -> None:
        shift, axis, angle = uniform_pose_noise(
            self._bias_pos[ids], self.bias_pos_range_m, self.bias_rot_range_rad
        )
        self._bias_pos[ids] = shift
        self._bias_quat[ids] = quat_unique(quat_from_angle_axis(angle, axis))

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        self._history.reset(batch_ids=None if isinstance(rows, slice) else rows)
        self._age[rows] = 0
        self._misses[rows] = 0
        self._dropped[rows] = False
        self._draw_bias(rows)
        return {}

    def _apply_noise(self, pose: torch.Tensor) -> torch.Tensor:
        shift, axis, angle = uniform_pose_noise(
            pose[:, :3], self.jitter_pos_range_m, self.jitter_rot_range_rad
        )
        position = pose[:, :3] + self._bias_pos + shift
        biased = quat_mul(self._bias_quat, pose[:, 3:])
        rotation = quat_mul(quat_from_angle_axis(angle, axis), biased)
        return torch.cat((position, quat_unique(rotation)), dim=-1)

    def _encode(self, env, pose: torch.Tensor) -> torch.Tensor:
        reference = env.command_manager.get_term(self.command_name)
        return encode_pen_pose(pose, pos_bound_m=reference.cfg.pos_bound_m)

    def _advance_reader(self):
        if self.dropout_prob > 0:
            self._dropped = dropout_step(
                self._dropped,
                self._misses,
                torch.rand(self.num_envs, device=self.device),
                self.dropout_prob,
                self.max_dropout_ticks,
                self.dropout_continue_prob,
            )
        else:
            self._dropped.zero_()
        self._misses = torch.where(self._dropped, self._misses + 1, 0)

        # The next measurement can catch up to the camera but cannot go
        # backwards in time. Newly reset rows have only one frame available.
        held_age = self._age + 1
        if self.delay_max:
            delay = torch.randint(self.delay_min, self.delay_max + 1, held_age.shape, device=self.device)
            delay = delay.minimum(held_age)
        else:
            delay = torch.zeros_like(held_age)
        age = torch.where(self._dropped, held_age, delay)
        self._age = age.minimum(self._history.current_length - 1).clamp_min(0)

    def __call__(
        self,
        env,
        command_name=None,
        robot_cfg=None,
        object_cfg=None,
        bias_pos_range_m=None,
        bias_rot_range_rad=None,
        jitter_pos_range_m=None,
        jitter_rot_range_rad=None,
        delay_ticks=None,
        dropout_prob=None,
        max_dropout_ticks=None,
        dropout_continue_prob=None,
        rollout_dropout_prob=None,
    ) -> torch.Tensor:
        pose = pen_pose_in_palm(env, self.robot_cfg, self.object_cfg)
        self._history.append(self._apply_noise(pose))
        self._advance_reader()
        return self._encode(env, self._history[self._age])

    def rollout_state(self, env) -> dict[str, torch.Tensor]:
        """Snapshot the most recent camera frame and the frame seen by the policy."""
        newest = self._history[torch.zeros_like(self._age)]
        return {
            "tracker_raw": self._encode(env, newest).clone(),
            "tracker_obs": self._encode(env, self._history[self._age]).clone(),
            "tracker_dropped": self._dropped[:, None].float(),
            "tracker_age": self._misses[:, None].float(),
            "tracker_bias_pos": self._bias_pos.clone(),
            "tracker_bias_rot": matrix_from_quat(self._bias_quat).flatten(1),
        }
