"""Hardware-free checks for the residual action filter."""

import numpy as np
import pytest

from unitree_dex5s_pen_spin.deploy.action import ResidualActionFilter
from unitree_dex5s_pen_spin.deploy.config import ACTION_ALPHA, ACTION_SCALE, RESIDUAL_CLIP


def test_initial_state_is_zero_and_reset_clears_ema():
    action_filter = ResidualActionFilter()
    np.testing.assert_array_equal(action_filter.processed, np.zeros(22, dtype=np.float32))
    processed, target = action_filter.step(np.zeros(22), np.ones(22))
    np.testing.assert_array_equal(processed, np.zeros(22))
    np.testing.assert_array_equal(target, np.ones(22))

    action_filter.step(np.full(22, 2.0), np.zeros(22))
    assert np.any(action_filter.processed != 0)
    action_filter.reset()
    np.testing.assert_array_equal(action_filter.processed, np.zeros(22, dtype=np.float32))


def test_scale_clip_and_ema_formula():
    action_filter = ResidualActionFilter()
    raw = np.array([2.0, -2.0, 0.2, -0.2] * 5 + [0.5, 1.0], dtype=np.float32)
    reference = np.linspace(-0.4, 0.4, 22, dtype=np.float32)
    processed, target = action_filter.step(raw, reference)

    clipped = np.clip(raw * np.float32(ACTION_SCALE), RESIDUAL_CLIP[0], RESIDUAL_CLIP[1])
    expected = (np.float32(1.0 - ACTION_ALPHA) * 0.0 + np.float32(ACTION_ALPHA) * clipped).astype(
        np.float32
    )
    np.testing.assert_array_equal(processed, expected)
    np.testing.assert_array_equal(target, (reference + expected).astype(np.float32))
    np.testing.assert_allclose(processed[:2], [0.18, -0.18], atol=1e-6)
    np.testing.assert_allclose(processed[2], 0.2 * ACTION_SCALE * ACTION_ALPHA, atol=1e-6)
    np.testing.assert_allclose(processed[3], -0.2 * ACTION_SCALE * ACTION_ALPHA, atol=1e-6)

    raw_next = np.full(22, -3.0, dtype=np.float32)
    processed_next, target_next = action_filter.step(raw_next, reference)
    expected_next = (
        np.float32(1.0 - ACTION_ALPHA) * expected
        + np.float32(ACTION_ALPHA) * np.float32(-RESIDUAL_CLIP[1])
    ).astype(np.float32)
    np.testing.assert_array_equal(processed_next, expected_next)
    np.testing.assert_array_equal(
        target_next, (reference + expected_next).astype(np.float32)
    )


def test_matches_training_filtered_residual_bit_for_bit():
    pytest.importorskip("torch")
    import torch

    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.transitions import filtered_residual

    rng = np.random.default_rng(11)
    raw_sequence = (rng.standard_normal((30, 22)) * 2.5).astype(np.float32)
    reference_sequence = (rng.standard_normal((30, 22)) * 0.3).astype(np.float32)

    for clip in (RESIDUAL_CLIP, None):
        action_filter = ResidualActionFilter(clip=clip)
        previous = torch.zeros(22, dtype=torch.float32)
        for raw, reference in zip(raw_sequence, reference_sequence, strict=True):
            processed, target = action_filter.step(raw, reference)
            expected_processed = filtered_residual(
                torch.tensor(raw),
                previous,
                ACTION_ALPHA,
                ACTION_SCALE,
                clip,
            )
            expected_target = torch.tensor(reference) + expected_processed
            np.testing.assert_array_equal(processed, expected_processed.numpy())
            np.testing.assert_array_equal(target, expected_target.numpy())
            previous = expected_processed


def test_custom_parameters_limit_cases_and_validation():
    raw = np.full(22, 0.9, dtype=np.float32)
    reference = np.zeros(22, dtype=np.float32)

    zero_alpha = ResidualActionFilter(alpha=0.0)
    processed, _ = zero_alpha.step(raw, reference)
    np.testing.assert_array_equal(processed, np.zeros(22, dtype=np.float32))

    full_alpha = ResidualActionFilter(alpha=1.0, scale=2.0, clip=(-0.1, 0.1))
    processed, _ = full_alpha.step(raw, reference)
    np.testing.assert_allclose(processed, 0.1, atol=1e-7)
    np.testing.assert_array_equal(full_alpha.processed, processed)

    for kwargs in (
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"alpha": np.nan},
        {"scale": np.inf},
        {"clip": (0.6, -0.6)},
    ):
        with pytest.raises(ValueError):
            ResidualActionFilter(**kwargs)

    with pytest.raises(ValueError):
        ResidualActionFilter().step(np.zeros(21), reference)
    with pytest.raises(ValueError):
        ResidualActionFilter().step(raw, np.zeros(23))
    bad = raw.copy()
    bad[4] = np.nan
    with pytest.raises(ValueError):
        ResidualActionFilter().step(bad, reference)
    bad_reference = reference.copy()
    bad_reference[1] = np.inf
    with pytest.raises(ValueError):
        ResidualActionFilter().step(raw, bad_reference)
