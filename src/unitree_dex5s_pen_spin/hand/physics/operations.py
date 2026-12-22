"""Sample independent scale factors for Dex5s joint gains."""

from __future__ import annotations

from typing import Sequence

import torch


def sample_independent_two_sided_scales(
    shape: Sequence[int],
    *,
    low: float,
    high: float,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample independent scales with equal probability below/above one.

    This applies the reset-time gain randomization: a 50/50
    mixture of ``Uniform(low, 1)`` and ``Uniform(1, high)``.  Every tensor
    element is sampled independently, so P and D can vary independently for
    every environment and every joint.
    """
    low = float(low)
    high = float(high)
    if not 0.0 < low <= 1.0 <= high:
        raise ValueError(f"Expected 0 < low <= 1 <= high, got {(low, high)}.")
    uniform = torch.rand(tuple(shape), device=device, dtype=dtype, generator=generator)
    upper_half = torch.rand(tuple(shape), device=device, dtype=dtype, generator=generator) >= 0.5
    below = low + (1.0 - low) * uniform
    above = 1.0 + (high - 1.0) * uniform
    return torch.where(upper_half, above, below)
