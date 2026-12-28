"""Direct checkpoint loading, PyTorch policy inference, and ONNX export."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.rl.networks import Actor

from .config import JOINT_VEL_SCALE

OBS_DIM = 163
ACTION_DIM = len(DEX5S_JOINT_ORDER)
CONTROL_HZ = 50
ACTION_ALPHA = 0.3
MIN_CHECKPOINT_BYTES = 1_000_000
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def is_lfs_pointer(path):
    """Return True when path is a Git LFS pointer or an implausibly small checkpoint."""
    path = Path(path)
    if path.stat().st_size < MIN_CHECKPOINT_BYTES:
        return True
    with path.open("rb") as stream:
        return stream.read(len(LFS_HEADER)).startswith(LFS_HEADER)


def load_checkpoint_actor(
    checkpoint_path,
    *,
    expected_parameters_sha256=None,
    expected_reference_signature=None,
    allow_asset_mismatch=False,
):
    """Load and validate the 163-to-22 Dex5s actor from a training checkpoint."""
    path = Path(checkpoint_path)
    if is_lfs_pointer(path):
        raise RuntimeError(
            f"{path} is a Git LFS pointer or truncated checkpoint; run `git lfs pull` "
            "to download the model"
        )
    # Training checkpoints store the NumPy random generator state alongside the modules.
    with torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint root must be a mapping")
    joint_names = checkpoint.get("joint_names")
    if not isinstance(joint_names, (list, tuple)) or list(joint_names) != list(DEX5S_JOINT_ORDER):
        raise ValueError("Checkpoint joint_names do not match DEX5S_JOINT_ORDER")
    config = checkpoint.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint is missing its config mapping")
    if config.get("control_hz") != CONTROL_HZ:
        raise ValueError(
            f"Expected a {CONTROL_HZ} Hz checkpoint, got control_hz={config.get('control_hz')!r}"
        )
    if config.get("action_alpha") != ACTION_ALPHA:
        raise ValueError(
            f"Expected action_alpha={ACTION_ALPHA}, got {config.get('action_alpha')!r}"
        )
    try:
        joint_vel_scale = float(config["joint_vel_scale"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Expected joint_vel_scale={JOINT_VEL_SCALE}, "
            f"got {config.get('joint_vel_scale')!r}"
        ) from exc
    if not math.isclose(joint_vel_scale, JOINT_VEL_SCALE, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"Expected joint_vel_scale={JOINT_VEL_SCALE}, "
            f"got {config.get('joint_vel_scale')!r}"
        )
    if not allow_asset_mismatch:
        if expected_parameters_sha256 is not None:
            actual_parameters = config.get("dex5s_parameters_sha256")
            if actual_parameters != expected_parameters_sha256:
                raise ValueError(
                    f"Checkpoint dex5s_parameters_sha256 {actual_parameters!r} does not match "
                    f"expected {expected_parameters_sha256!r}; pass "
                    "--allow-checkpoint-asset-mismatch only for bench diagnostics"
                )
        if expected_reference_signature is not None:
            actual_signature = checkpoint.get("reference_signature")
            if actual_signature != expected_reference_signature:
                raise ValueError(
                    f"Checkpoint reference_signature {actual_signature!r} does not match "
                    f"expected {expected_reference_signature!r}; pass "
                    "--allow-checkpoint-asset-mismatch only for bench diagnostics"
                )

    if checkpoint.get("actor_ema") is not None:
        state = checkpoint["actor_ema"]
    else:
        modules = checkpoint.get("modules")
        state = modules.get("actor") if isinstance(modules, Mapping) else None
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint has no actor_ema or modules['actor'] state dict")
    try:
        mean = state["norm.mean"]
        var = state["norm.var"]
        output_weight = state["net.6.weight"]
    except KeyError as exc:
        raise ValueError(f"Checkpoint actor state is missing {exc.args[0]!r}") from exc
    if tuple(mean.shape) != (OBS_DIM,) or tuple(var.shape) != (OBS_DIM,):
        raise ValueError(f"Checkpoint actor must have observation dimension {OBS_DIM}")
    if output_weight.ndim != 2 or output_weight.shape[0] != ACTION_DIM:
        raise ValueError(f"Checkpoint actor must have action dimension {ACTION_DIM}")
    actor = Actor(OBS_DIM, ACTION_DIM)
    try:
        actor.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Checkpoint actor state does not match Actor(163, 22): {exc}") from exc
    return actor.to("cpu").eval()


def _validate_observation(obs):
    vector = np.asarray(obs, dtype=np.float32)
    if vector.shape != (OBS_DIM,):
        raise ValueError(f"Expected observation shape ({OBS_DIM},), got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("Observation contains non-finite values")
    return vector


def _validate_action(action):
    action = np.asarray(action, dtype=np.float32)
    if (
        action.shape != (ACTION_DIM,)
        or not np.isfinite(action).all()
        or not np.all(np.abs(action) <= 1.0 + 1e-5)
    ):
        raise RuntimeError("Actor returned a non-finite or out-of-range action")
    return np.clip(action, -1.0, 1.0).astype(np.float32)


class TorchPolicy:
    """CPU actor wrapper with deterministic inference and action validity checks."""

    def __init__(self, actor):
        torch.set_num_threads(1)
        self.actor = actor.to("cpu").eval()

    @classmethod
    def from_checkpoint(cls, checkpoint_path, **kwargs):
        return cls(load_checkpoint_actor(checkpoint_path, **kwargs))

    def act(self, obs):
        vector = _validate_observation(obs)
        with torch.inference_mode():
            output = self.actor(torch.from_numpy(vector).unsqueeze(0))[0]
        action = output.detach().cpu().numpy().astype(np.float32, copy=False)
        return _validate_action(action.copy())


class OnnxPolicy:
    """CPU ONNX runtime wrapper for the exported RunningNorm + MLP + tanh actor."""

    def __init__(self, model_path):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "OnnxPolicy requires onnxruntime; install it or use the PyTorch engine"
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = {item.name for item in self.session.get_inputs()}
        outputs = {item.name for item in self.session.get_outputs()}
        if "policy" not in inputs or "action" not in outputs:
            raise ValueError("ONNX model must expose input 'policy' and output 'action'")
        self.input_name = "policy"
        self.output_name = "action"

    def act(self, obs):
        vector = _validate_observation(obs)
        raw = self.session.run([self.output_name], {self.input_name: vector[None]})[0]
        output = np.asarray(raw, dtype=np.float32)
        if output.shape == (1, ACTION_DIM):
            action = output[0]
        elif output.shape == (ACTION_DIM,):
            action = output
        else:
            raise RuntimeError(f"ONNX model returned unexpected action shape {output.shape}")
        return _validate_action(action.copy())


def _run_onnx(model_path, observations):
    try:
        import onnxruntime as ort
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        evaluator = ReferenceEvaluator(str(model_path))
        return np.asarray(evaluator.run(None, {"policy": observations})[0], dtype=np.float32)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return np.asarray(session.run(["action"], {"policy": observations})[0], dtype=np.float32)


def export_onnx(
    checkpoint_path,
    output_path,
    *,
    expected_parameters_sha256=None,
    expected_reference_signature=None,
    allow_asset_mismatch=False,
):
    """Export the checkpoint actor to opset-17 ONNX and verify it matches PyTorch."""
    actor = load_checkpoint_actor(
        checkpoint_path,
        expected_parameters_sha256=expected_parameters_sha256,
        expected_reference_signature=expected_reference_signature,
        allow_asset_mismatch=allow_asset_mismatch,
    )
    output_path = Path(output_path)
    temporary = output_path.with_name(output_path.name + ".tmp")
    dummy = torch.zeros(4, OBS_DIM, dtype=torch.float32)
    torch.onnx.export(
        actor,
        dummy,
        str(temporary),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["policy"],
        output_names=["action"],
        dynamic_axes={"policy": {0: "batch"}, "action": {0: "batch"}},
        dynamo=False,
    )
    rng = np.random.default_rng(0)
    observations = np.concatenate(
        [np.zeros((1, OBS_DIM), dtype=np.float32), rng.standard_normal((8, OBS_DIM)).astype(np.float32)],
        axis=0,
    )
    with torch.inference_mode():
        expected = actor(torch.from_numpy(observations)).numpy()
    actual = _run_onnx(temporary, observations)
    max_difference = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(max_difference) or max_difference > 1e-5:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"ONNX export diverged from PyTorch: max absolute difference {max_difference:.3e}"
        )
    temporary.replace(output_path)
    return max_difference
