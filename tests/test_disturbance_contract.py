"""CPU checks for disturbance state across warmup and partial episode resets."""

from types import SimpleNamespace as NS

import pytest
import torch


def test_delayed_camera_reset_does_not_replay_previous_episode(monkeypatch):
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.policy import observation_groups
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import pose_tracker

    cfg = observation_groups()["policy"].object_pose
    cfg.params.update(
        delay_ticks=(1, 1),
        dropout_prob=0.0,
        bias_pos_range_m=(0.0, 0.0),
        bias_rot_range_rad=(0.0, 0.0),
        jitter_pos_range_m=(0.0, 0.0),
        jitter_rot_range_rad=(0.0, 0.0),
    )
    command = NS(cfg=NS(pos_bound_m=0.25))
    env = NS(num_envs=2, device="cpu", command_manager=NS(get_term=lambda name: command))
    pose = torch.zeros(2, 7)
    pose[:, 6] = 1.0
    monkeypatch.setattr(pose_tracker, "pen_pose_in_palm", lambda *args: pose)
    tracker = pose_tracker.PoseTrackerObs(cfg, env)
    first = tracker(env).clone()
    pose[:, 0] = 0.03
    torch.testing.assert_close(tracker(env), first)
    snapshot = tracker.rollout_state(env)
    torch.testing.assert_close(snapshot["tracker_obs"], first)

    tracker.reset(torch.tensor([1]))
    pose[:, 0] = 0.09
    observed = tracker(env)
    previous = snapshot["tracker_raw"][0]
    current = tracker.rollout_state(env)["tracker_raw"][1]
    assert first[0, 0] < previous[0] < current[0]
    torch.testing.assert_close(observed, torch.stack((previous, current)))
