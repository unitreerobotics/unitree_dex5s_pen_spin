"""Load palm-relative motion clips and advance one reference clock per simulator row."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    combine_frame_transforms,
    convert_quat,
    quat_inv,
    quat_mul,
    quat_unique,
    subtract_frame_transforms,
)

from ..dataset import load_dataset
from ..sampling import StartSampler

DEFAULT_POS_BOUND_M = 0.25


def finite_diff(values: torch.Tensor, dt: float) -> torch.Tensor:
    """One forward derivative per frame, carrying the last estimate to the endpoint."""
    if len(values) < 2:
        return torch.zeros_like(values)
    velocity = values.diff(dim=0) / dt
    return torch.cat((velocity, velocity[-1:]))


def _angular_velocity(quats, dt):
    if len(quats) < 2:
        return torch.zeros_like(quats[:, :3])
    rotation = quat_mul(quats[1:], quat_inv(quats[:-1]))
    rotation = quat_unique(rotation / rotation.norm(dim=-1, keepdim=True))
    vector = rotation[:, :3]
    sine = vector.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, rotation[:, 3:].clamp(-1, 1))
    velocity = (vector / sine.clamp_min(1e-8)) * (angle / dt)
    return torch.cat((velocity, velocity[-1:]))


def _unit_quat(quat):
    norm = quat.norm(dim=-1, keepdim=True)
    if (norm == 0).any():
        raise ValueError("Zero quaternion in motion reference")
    return quat / norm


def _read_clip(path, cfg, dt):
    """Convert archived world poses on CPU to keep reference signatures device independent."""
    from .observations import points_to_palm_frame

    with np.load(path, allow_pickle=False) as archive:
        if "joint_names" in archive and tuple(archive["joint_names"]) != tuple(cfg.joint_names):
            raise ValueError(f"{path} has incompatible joint names or order")
        joints = torch.as_tensor(archive["reference_qpos"], dtype=torch.float32)
        wrist = torch.as_tensor(archive["wrist_pose_w"], dtype=torch.float32)
        pen = torch.as_tensor(archive["object_pose_w"], dtype=torch.float32)
        points = torch.as_tensor(archive["link_pos_w"], dtype=torch.float32)
    if joints.ndim != 2 or joints.shape[1] != len(cfg.joint_names):
        raise ValueError(f"Unexpected joint array in {path} with shape {joints.shape}")
    if points.shape != (len(joints), len(cfg.link_names), 3):
        raise ValueError(f"Unexpected link array in {path} with shape {points.shape}")

    palm = _unit_quat(convert_quat(wrist[:, 3:], to="xyzw"))
    if cfg.clip_wrist_to_palm_quat is not None:
        correction = _unit_quat(palm.new_tensor(cfg.clip_wrist_to_palm_quat))
        palm = quat_mul(palm, correction.expand_as(palm))
    orientation = _unit_quat(convert_quat(pen[:, 3:], to="xyzw"))
    relative = subtract_frame_transforms(wrist[:, :3], palm, pen[:, :3], orientation)
    return {
        "joint_pos": joints,
        "joint_vel": finite_diff(joints, dt),
        "wrist_pose_w": torch.cat((wrist[:, :3], palm), dim=-1),
        "object_pose": torch.cat(relative, dim=-1),
        "link_pos": points_to_palm_frame(points, palm_pos=wrist[:, :3], palm_quat=palm),
    }


class PenSpinReferenceCommand(CommandTerm):
    def __init__(self, cfg: PenSpinReferenceCommandCfg, env):
        super().__init__(cfg, env)
        from .observations import encode_pen_pose

        if not cfg.joint_names or not cfg.link_names:
            raise ValueError("Reference tracking requires joint_names and link_names")
        if not 0 < cfg.pos_bound_m < math.inf:
            raise ValueError("pos_bound_m must be finite and positive")

        dataset = load_dataset(cfg.recipe_path, root=cfg.clips_root, verify=True)
        dt = dataset.frame_dt
        if not 0 < dt < math.inf or abs(dt - env.step_dt) > 0.001 * env.step_dt:
            raise ValueError(f"Clip interval {dt} is incompatible with control interval {env.step_dt}")
        self.clip_ids = tuple(clip.clip_id for clip in dataset.clips)
        clips = [_read_clip(c.path, cfg, dt) for c in dataset.clips]
        lengths = torch.tensor([len(c["joint_pos"]) for c in clips], device=self.device, dtype=torch.long)
        self._trajectory_ends = lengths.cumsum(0)
        self._trajectory_starts = self._trajectory_ends - lengths
        self.group = SimpleNamespace(
            trajectory_end=self._trajectory_ends, num_trajectories=len(clips), frame_dt=dt
        )
        self._frames = {key: torch.cat([c[key] for c in clips]).to(self.device) for key in clips[0]}
        self.reference_contact_weights = None
        self.reference_contact_metadata = None
        self.reference_contact_signature = None
        self.reference_contact_anchors = None
        self._bind_mount_frame()
        self._pen_pose_features = encode_pen_pose(self._frames["object_pose"], pos_bound_m=cfg.pos_bound_m)

        self.trajectory_ids = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.time_steps = torch.zeros_like(self.trajectory_ids)
        self._reset_prepared = torch.zeros_like(self.trajectory_ids, dtype=torch.bool)
        self._sampler = StartSampler(lengths, dt, cfg)
        self._episode_start_steps = torch.zeros_like(self.time_steps)
        names = self._sampler.metric_names
        self._sample_stats = {key: torch.zeros(self.num_envs, device=self.device) for key in names}
        self.metrics = {key: torch.zeros_like(value) for key, value in self._sample_stats.items()}

    def _bind_mount_frame(self) -> None:
        from .pose_utils import normalize_mount_pose

        if self.cfg.fixed_wrist_pose_w is None:
            raise ValueError("Reference tracking requires a fixed_wrist_pose_w")
        wrist_pose = normalize_mount_pose(self.cfg.fixed_wrist_pose_w, device=self.device)
        wrist = wrist_pose.expand_as(self._frames["wrist_pose_w"])
        self._frames["wrist_pose_w"] = wrist
        pen = self._frames["object_pose"]
        position, quat = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], pen[:, :3], pen[:, 3:])
        # Differentiate each clip separately so the next clip cannot affect its last velocity.
        lengths = (self._trajectory_ends - self._trajectory_starts).tolist()
        dt = self.group.frame_dt
        self._frames["object_linvel_w"] = torch.cat([finite_diff(p, dt) for p in position.split(lengths)])
        self._frames["object_angvel_w"] = torch.cat([_angular_velocity(q, dt) for q in quat.split(lengths)])

    @property
    def joint_names(self):
        return tuple(self.cfg.joint_names)

    @property
    def trajectory_starts(self):
        return self._trajectory_starts[self.trajectory_ids]

    @property
    def trajectory_ends(self):
        return self._trajectory_ends[self.trajectory_ids]

    @property
    def trajectory_lengths(self):
        return self.trajectory_ends - self.trajectory_starts

    @property
    def frame_ids(self):
        return (self.trajectory_starts + self.time_steps.clamp_min(0)).minimum(self.trajectory_ends - 1)

    @property
    def holding_first_frame(self):
        return self.time_steps < 0

    def _slice(self, key: str) -> torch.Tensor:
        return self._frames[key][self.frame_ids]

    @property
    def wrist_pose_w(self):
        pose = self._slice("wrist_pose_w")
        pose[:, :3] += self._env.scene.env_origins
        return pose

    @property
    def joint_pos(self):
        return self._slice("joint_pos")

    @property
    def link_pos(self):
        return self._slice("link_pos")

    @property
    def object_pose(self):
        return self._slice("object_pose")

    @property
    def pen_pose_features(self):
        return self._pen_pose_features[self.frame_ids]

    @property
    def command(self):
        return torch.cat((self.joint_pos, self.pen_pose_features, self.link_pos.flatten(1)), dim=-1)

    @property
    def joint_vel(self):
        return self._slice("joint_vel") * (~self.holding_first_frame[:, None])

    @property
    def object_linvel_w(self):
        return self._slice("object_linvel_w") * (~self.holding_first_frame[:, None])

    @property
    def object_angvel_w(self):
        return self._slice("object_angvel_w") * (~self.holding_first_frame[:, None])

    def _hold_first_frame(self, env_ids: torch.Tensor) -> None:
        if self.cfg.init_hold_prob <= 0:
            return
        draw = torch.rand(len(env_ids), device=self.device)
        held = env_ids[draw < self.cfg.init_hold_prob]
        low, high = (round(t / self.group.frame_dt) for t in self.cfg.init_hold_s)
        self.time_steps[held] = -torch.randint(low, high + 1, (len(held),), device=self.device)

    def prepare_reset(self, env_ids: torch.Tensor) -> None:
        """Credit finished episodes before drawing the references used by reset events."""
        if not len(env_ids):
            return
        manager = self._env.termination_manager
        finished = manager.terminated | manager.time_outs
        eligible = finished & ~manager.get_term("unstable") & (self._env.episode_length_buf > 0)
        rows = env_ids[eligible[env_ids]]
        clips = self.trajectory_ids[rows]
        failed = manager.terminated[rows]
        self._sampler.record(clips, self._episode_start_steps[rows], self.time_steps[rows], failed)

        selected, steps, stats = self._sampler.sample(len(env_ids))
        self.trajectory_ids[env_ids] = selected
        self.time_steps[env_ids] = steps
        self._hold_first_frame(env_ids)
        self._episode_start_steps[env_ids] = self.time_steps[env_ids]
        for name, value in stats.items():
            self._sample_stats[name][env_ids] = value
        self._reset_prepared[env_ids] = True

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # The event manager may already have used this sample to write simulator state.
        missing = env_ids[~self._reset_prepared[env_ids]]
        if len(missing):
            self.prepare_reset(missing)
        self._reset_prepared[env_ids] = False

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.time_steps.add_(1)
            self._sampler.tick()
        else:
            self.time_steps[env_ids] += 1

    def _update_metrics(self) -> None:
        for name, value in self._sample_stats.items():
            self.metrics[name].copy_(value)


@configclass
class PenSpinReferenceCommandCfg(CommandTermCfg):
    class_type: str = "unitree_dex5s_pen_spin.tasks.pen_spin.mdp.commands:PenSpinReferenceCommand"
    resampling_time_range: tuple[float, float] = (1e8, 1e8)
    recipe_path: str = ""
    clips_root: str | None = None
    pos_bound_m: float = DEFAULT_POS_BOUND_M
    adaptive_sampling_ema_decay: float = 0.99
    adaptive_sampling_uniform_mix: float = 0.2
    adaptive_sampling_bin_seconds: float = 0.5
    adaptive_sampling_update_steps: int = 40
    adaptive_sampling_kernel_size: int = 1
    adaptive_sampling_kernel_decay: float = 0.8
    init_hold_prob: float = 0.15
    init_hold_s: tuple[float, float] = (0.4, 2.5)
    joint_names: tuple[str, ...] = ()
    link_names: tuple[str, ...] = ()
    fixed_wrist_pose_w: tuple[float, float, float, float, float, float, float] | None = None
    clip_wrist_to_palm_quat: tuple[float, float, float, float] | None = None

    def build(self, env) -> PenSpinReferenceCommand:
        return PenSpinReferenceCommand(self, env)
