"""Check the statistics shared by TensorBoard, W&B and the training console."""

from types import SimpleNamespace

import pytest
import torch

from unitree_dex5s_pen_spin.rl.episodes import REWARD_GROUPS, TERMINATIONS, TRACKING, EpisodeWindow


def test_completed_episode_window():
    names = [key for group in REWARD_GROUPS.values() for key in group][::-1]
    rewards = torch.zeros(4, len(names))
    rewards[:, names.index("object_rot")] = torch.tensor([100.0, 2.0, 4.0, 6.0])
    rewards[:, names.index("torque")] = -1
    rewards[:, names.index("mech_power")] = -0.5
    reasons = {name: torch.zeros(4, dtype=torch.bool) for name in TERMINATIONS}
    reasons["dropped"][1] = True
    reasons["pen_tilt_limit"][2] = True
    # Row 2 reaches the last frame and fails on the same step.
    reasons["clip_completed"] = torch.tensor([False, False, True, True])
    env = SimpleNamespace(
        device="cpu",
        episode_length_buf=torch.tensor([10, 1, 2, 3]),
        termination_manager=SimpleNamespace(
            get_term=reasons.__getitem__, terminated=reasons["dropped"] | reasons["pen_tilt_limit"]
        ),
        reward_manager=SimpleNamespace(active_terms=names, _episode_sum_buf=rewards),
        metrics_manager=SimpleNamespace(
            sums={name: torch.tensor([0.0, 1.0, 4.0, 9.0]) for name in TRACKING.values()}
        ),
    )
    window = EpisodeWindow(3, env)
    window.complete(torch.empty(0, dtype=torch.long))
    assert window.summary() == {}
    window.complete(torch.tensor([0, 1]))
    window.complete(torch.tensor([2, 3]))
    stats = window.summary()
    assert stats["episode/completion_rate"] == pytest.approx(1 / 3)
    assert stats["termination/dropped"] == pytest.approx(1 / 3)
    assert stats["tracking/position_error_cm"] == pytest.approx(2)
    assert stats["episode/length_steps"] == 2
    assert stats["reward/energy"] == -1.5
    assert stats["episode/return"] == 2.5
    assert sum(x for name, x in stats.items() if name.startswith("reward/")) == stats["episode/return"]
    window.complete(torch.arange(4))
    assert window.summary() == stats
