from types import SimpleNamespace

import torch

from unitree_dex5s_pen_spin.tasks.pen_spin.sampling import StartSampler


def sampler():
    cfg = SimpleNamespace(
        adaptive_sampling_ema_decay=0.5,
        adaptive_sampling_uniform_mix=0.2,
        adaptive_sampling_update_steps=2,
        adaptive_sampling_bin_seconds=0.04,
        adaptive_sampling_kernel_size=2,
        adaptive_sampling_kernel_decay=0.5,
    )
    return StartSampler(torch.tensor([6, 4, 1]), 0.02, cfg)


def test_clip_and_hold_boundaries():
    s = sampler()
    assert s.starts.tolist() == [0, 2, 4, 0, 2, 0]
    assert s.widths.tolist() == [2, 2, 1, 2, 1, 1]
    assert s.bin_ids(torch.tensor([0, 0, 1, 1, 2]), torch.tensor([-10, 5, -1, 3, 0])).tolist() == [
        0,
        2,
        3,
        4,
        5,
    ]
    assert s.neighbors.tolist() == [[0, 1], [1, 2], [2, 2], [3, 4], [4, 4], [5, 5]]
    torch.testing.assert_close(s.probabilities(), torch.full((6,), 1 / 6))


def test_trials_count_only_bins_entered_and_failures_only_on_exit():
    s = sampler()
    s.record(
        torch.tensor([0, 0, 1]),
        torch.tensor([-5, 2, 0]),
        torch.tensor([4, 3, 3]),
        torch.tensor([False, True, True]),
    )
    assert s.pending.tolist() == [[1, 2, 1, 1, 1, 0], [0, 1, 0, 0, 1, 0]]
    s.tick()
    assert not s.scores.any()
    s.tick()
    assert not s.pending.any()
    assert s.scores.tolist() == [0.0, 0.375, 0.0, 0.0, 0.5, 0.0]
    assert s.probabilities()[2] == s.probabilities()[5]
    torch.testing.assert_close(s.probabilities().sum(), torch.tensor(1.0))


def test_seeded_sampling_order():
    s = sampler()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        bins = torch.multinomial(torch.full((6,), 1 / 6), 64, replacement=True)
        offsets = (torch.rand(64) * s.widths[bins]).long()
        torch.manual_seed(42)
        clips, steps, stats = s.sample(64)
        assert torch.equal(clips, s.clips[bins])
        assert torch.equal(steps, s.starts[bins] + offsets)
        assert torch.all(steps < s.slots[clips])
        torch.testing.assert_close(stats["sampling_entropy"], torch.tensor(1.0))


def test_partial_resets_preserve_global_bin_update_clock():
    import pytest

    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.commands import PenSpinReferenceCommand

    motion = object.__new__(PenSpinReferenceCommand)
    motion.time_steps = torch.tensor([1, 2, 3])
    motion._sampler = sampler()
    motion._update_command(torch.tensor([0, 2]))
    assert motion.time_steps.tolist() == [2, 2, 4]
    assert motion._sampler.steps == 0
    motion._update_command()
    assert motion._sampler.steps == 1
