"""Regression checks for the December 2 shaft tracking reward."""

import math
from types import SimpleNamespace

import pytest
import torch

from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.transitions import axis_point_score


def test_axis_point_score_matches_original_points_and_gradients():
    rng = torch.Generator().manual_seed(42)
    pos, target = torch.randn(2, 128, 3, generator=rng, dtype=torch.float64) * 0.02
    axis, ref_axis = torch.nn.functional.normalize(
        torch.randn(2, 128, 3, generator=rng, dtype=torch.float64), dim=-1
    )
    pos.requires_grad_()
    axis.requires_grad_()
    # The original averages two Euclidean distances before squaring.
    points = torch.stack((pos + 0.1 * axis, pos - 0.1 * axis), dim=1)
    refs = torch.stack((target + 0.1 * ref_axis, target - 0.1 * ref_axis), dim=1)
    expected = torch.exp(-((points - refs).norm(dim=-1).mean(-1) / 0.04).square())
    score = axis_point_score(pos, axis, target, ref_axis, 0.1, 0.04)
    torch.testing.assert_close(score, expected)
    torch.testing.assert_close(
        torch.autograd.grad(score.sum(), (pos, axis)),
        torch.autograd.grad(expected.sum(), (pos, axis)),
    )


def test_simulator_tracks_slide_and_tilt_but_ignores_roll(monkeypatch):
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.environment import dex5s_pen_spin_env_cfg
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import rewards

    task = dex5s_pen_spin_env_cfg()
    term = task.rewards["object_rot"]
    assert term.weight == 8.0
    assert term.params["axis_point_radius_m"] == 0.10
    assert term.params["sigma"] == 0.04
    target = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(4, 1)
    current = target.clone()
    current[1, 0] = 0.04  # slide along the shaft
    current[2, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # roll by 180 degrees
    half_angle = math.radians(10)
    current[3, 3:] = torch.tensor([0.0, 0.0, math.sin(half_angle), math.cos(half_angle)])
    monkeypatch.setattr(rewards, "pen_pose_in_palm", lambda *args: current)
    motion = SimpleNamespace(object_pose=target)
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: motion))
    actual = term.weight * term.func(env, **term.params)
    tilted = math.exp(-((0.2 * math.sin(half_angle) / 0.04) ** 2))
    torch.testing.assert_close(actual, 8 * torch.tensor([1.0, math.exp(-1), 1.0, tilted]))
