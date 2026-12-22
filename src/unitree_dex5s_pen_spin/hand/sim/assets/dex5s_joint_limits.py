"""Apply the shared Dex5s joint-limit contract to an articulation."""

import torch

from unitree_dex5s_pen_spin.hand.core.dex5s_limits import (
    LIMIT_PARAMETERS,
    scaled_joint_limits,
)


def apply_joint_limit_parameters(hand):
    """Apply exported limits before consumers cache hard/soft/action limits; once per articulation."""
    parameters = getattr(hand.cfg, "dex5s_joint_limit_parameters", {})
    if not parameters or getattr(hand, "_dex5s_joint_limits_applied", False):
        return
    reference = hand.data.joint_pos_limits.torch.clone()
    expected = torch.tensor(
        [parameters[n]["reference_rad"] for n in hand.joint_names], device=hand.device, dtype=reference.dtype
    )
    if not torch.allclose(reference, expected.expand_as(reference), rtol=1e-5, atol=1e-6):
        raise ValueError("Fitted joint-limit reference does not match the training asset")
    scales = torch.tensor(
        [[parameters[n][key] for key in LIMIT_PARAMETERS] for n in hand.joint_names],
        device=hand.device,
        dtype=reference.dtype,
    )
    hand.write_joint_position_limit_to_sim_index(limits=scaled_joint_limits(reference, scales).contiguous())
    hand._dex5s_joint_limits_applied = True
