"""Training progress shared by motion resets, actuator noise and disturbances."""

import torch


def curriculum_progress(env, term_name: str, default: float = 1.0) -> float:
    manager = getattr(env, "curriculum_manager", None)
    value = getattr(manager, "_curriculum_state", {}).get(term_name)
    if isinstance(value, dict):
        value = next(iter(value.values()), None)
    if isinstance(value, torch.Tensor):
        value = value.float().mean() if value.numel() else None
    return default if value is None else float(value)


def linear_schedule(env, env_ids, warmup_frac: float = 0.125, rampup_frac: float = 0.75) -> dict[str, float]:
    """Use a global clock so a partial reset sees the same schedule as a full reset."""
    if not 0 <= warmup_frac < rampup_frac <= 1:
        raise ValueError("Expected 0 <= warmup_frac < rampup_frac <= 1")
    fraction = env.common_step_counter / max(1, env.max_common_steps)
    progress = (fraction - warmup_frac) / (rampup_frac - warmup_frac)
    return {"value": min(1.0, max(0.0, progress))}
