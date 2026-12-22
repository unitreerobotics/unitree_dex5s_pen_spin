"""Load the averaged Dex5s actor for playback and evaluation."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load_policy(path, device):
    import numpy as np
    import torch

    from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
    from unitree_dex5s_pen_spin.rl.networks import Actor

    # The training checkpoint also contains NumPy's random generator state.
    with torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    # Playback exports retain sensor parameters but omit training-only settings.
    if "modules" not in checkpoint:
        recipe = json.loads((ROOT / "config.json").read_text())
        for key in (
            "control_hz",
            "dex5s_parameters_sha256",
            "camera_dropout",
            "joint_vel_scale",
            "adaptive_sampling",
        ):
            if cfg.get(key) != recipe[key]:
                raise ValueError(f"Incompatible playback checkpoint setting: {key}")
        cfg = {**recipe, **cfg}
    if tuple(checkpoint["joint_names"]) != DEX5S_JOINT_ORDER or cfg["control_hz"] != 50:
        raise ValueError("Expected a 50 Hz Dex5s checkpoint with the training joint order.")
    state = (
        checkpoint["actor_ema"] if checkpoint.get("actor_ema") is not None else checkpoint["modules"]["actor"]
    )
    actor = Actor(state["norm.mean"].numel(), len(DEX5S_JOINT_ORDER))
    actor.load_state_dict(state)
    print(f"Loaded {path.name}, iteration {checkpoint['iteration']}", flush=True)
    return actor.to(device).eval(), cfg
