# SPDX-License-Identifier: BSD-3-Clause
"""Hardware-free checks for checkpoint loading and policy inference."""

import importlib.util
import sys
import types

import numpy as np
import pytest
import torch

from unitree_dex5s_pen_spin.deploy.policy import (
    ACTION_DIM,
    OBS_DIM,
    OnnxPolicy,
    TorchPolicy,
    _validate_action,
    export_onnx,
    is_lfs_pointer,
    load_checkpoint_actor,
)
from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.rl.networks import Actor

DEFAULT_CONFIG = {
    "control_hz": 50,
    "action_alpha": 0.3,
    "joint_vel_scale": 0.25,
    "dex5s_parameters_sha256": "hash-production",
    "pen_context_layout": "reference-com",
}


def constant_actor_state(value):
    actor = Actor(OBS_DIM, ACTION_DIM)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.net[6].bias.fill_(value)
        actor.norm.mean.zero_()
        actor.norm.var.fill_(1.0)
        actor.norm.count.fill_(1.0)
    return actor.state_dict()


def random_actor_state(seed=0):
    torch.manual_seed(seed)
    actor = Actor(OBS_DIM, ACTION_DIM)
    with torch.no_grad():
        actor.net[6].weight.mul_(100.0)
        actor.net[6].bias.uniform_(-0.1, 0.1)
    return actor.state_dict()


def write_checkpoint(
    path,
    *,
    actor_state=None,
    ema_state=None,
    joint_names=None,
    config=None,
    reference_signature="sig-production",
):
    checkpoint = {
        "format_version": 4,
        "iteration": 17,
        "reference_signature": reference_signature,
        "joint_names": list(DEX5S_JOINT_ORDER) if joint_names is None else joint_names,
        "config": dict(DEFAULT_CONFIG) if config is None else config,
        "modules": {"actor": actor_state if actor_state is not None else constant_actor_state(0.25)},
        "actor_ema": ema_state,
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "pad": torch.zeros(400_000),
    }
    torch.save(checkpoint, path)
    assert path.stat().st_size >= 1_000_000
    return path


def test_loads_padded_checkpoint_and_policy_contract(tmp_path):
    path = write_checkpoint(tmp_path / "model.pt", ema_state=constant_actor_state(0.4))
    assert not is_lfs_pointer(path)
    actor = load_checkpoint_actor(path)
    assert not actor.training
    policy = TorchPolicy(actor)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    action = policy.act(obs)
    assert action.shape == (ACTION_DIM,)
    assert action.dtype == np.float32
    assert np.isfinite(action).all()
    assert action.min() >= -1.0 and action.max() <= 1.0
    np.testing.assert_allclose(action, np.full(ACTION_DIM, np.tanh(0.4)), atol=1e-6)


def test_lfs_pointer_and_tiny_checkpoint_are_rejected(tmp_path):
    pointer = tmp_path / "pointer.pt"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef\n"
        "size 123776611\n"
    )
    assert is_lfs_pointer(pointer)
    with pytest.raises(RuntimeError, match="git lfs pull"):
        load_checkpoint_actor(pointer)

    tiny = tmp_path / "tiny.pt"
    torch.save({"modules": {"actor": {"norm.mean": torch.zeros(1)}}}, tiny)
    assert tiny.stat().st_size < 1_000_000
    assert is_lfs_pointer(tiny)
    with pytest.raises(RuntimeError, match="git lfs pull"):
        load_checkpoint_actor(tiny)


def test_actor_ema_is_preferred_with_regular_actor_fallback(tmp_path):
    actor_state = constant_actor_state(-0.5)
    ema_state = constant_actor_state(0.6)
    preferred = write_checkpoint(
        tmp_path / "ema.pt", actor_state=actor_state, ema_state=ema_state
    )
    policy = TorchPolicy.from_checkpoint(preferred)
    action = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
    np.testing.assert_allclose(action, np.tanh(0.6), atol=1e-6)

    fallback = write_checkpoint(
        tmp_path / "regular.pt", actor_state=actor_state, ema_state=None
    )
    action = TorchPolicy.from_checkpoint(fallback).act(np.zeros(OBS_DIM, dtype=np.float32))
    np.testing.assert_allclose(action, np.tanh(-0.5), atol=1e-6)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"joint_names": list(reversed(DEX5S_JOINT_ORDER))}, "joint_names"),
        ({"config": DEFAULT_CONFIG | {"control_hz": 100}}, "control_hz"),
        ({"config": DEFAULT_CONFIG | {"action_alpha": 0.2}}, "action_alpha"),
        (
            {
                "config": {
                    key: value
                    for key, value in DEFAULT_CONFIG.items()
                    if key != "joint_vel_scale"
                }
            },
            "joint_vel_scale",
        ),
        ({"config": DEFAULT_CONFIG | {"joint_vel_scale": 0.2}}, "joint_vel_scale"),
        ({"config": DEFAULT_CONFIG | {"joint_vel_scale": True}}, "joint_vel_scale"),
        ({"actor_state": Actor(162, ACTION_DIM).state_dict()}, "observation dimension"),
        ({"actor_state": Actor(OBS_DIM, 21).state_dict()}, "action dimension"),
    ],
)
def test_checkpoint_schema_validation(tmp_path, overrides, message):
    path = write_checkpoint(tmp_path / "bad.pt", **overrides)
    with pytest.raises(ValueError, match=message):
        load_checkpoint_actor(path)


def test_checkpoint_strict_state_loading_errors(tmp_path):
    missing_key = constant_actor_state(0.2)
    del missing_key["net.6.weight"]
    path = write_checkpoint(tmp_path / "missing.pt", actor_state=missing_key)
    with pytest.raises(ValueError, match="net.6.weight"):
        load_checkpoint_actor(path)

    incomplete = constant_actor_state(0.2)
    del incomplete["net.0.bias"]
    path = write_checkpoint(tmp_path / "incomplete.pt", actor_state=incomplete)
    with pytest.raises(ValueError, match="Actor"):
        load_checkpoint_actor(path)

    no_actor = write_checkpoint(tmp_path / "no_actor.pt")
    with torch.serialization.safe_globals(
        [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    ):
        data = torch.load(no_actor, map_location="cpu", weights_only=True)
    data["actor_ema"] = None
    data["modules"] = {}
    torch.save(data, no_actor)
    with pytest.raises(ValueError, match="actor_ema"):
        load_checkpoint_actor(no_actor)


def test_provenance_mismatch_and_override(tmp_path):
    path = write_checkpoint(tmp_path / "provenance.pt")
    with pytest.raises(ValueError, match="dex5s_parameters_sha256"):
        load_checkpoint_actor(
            path,
            expected_parameters_sha256="hash-wrong",
            expected_reference_signature="sig-production",
        )
    with pytest.raises(ValueError, match="reference_signature"):
        load_checkpoint_actor(
            path,
            expected_parameters_sha256="hash-production",
            expected_reference_signature="sig-wrong",
        )
    actor = load_checkpoint_actor(
        path,
        expected_parameters_sha256="hash-production",
        expected_reference_signature="sig-production",
    )
    assert actor is not None
    actor = load_checkpoint_actor(
        path,
        expected_parameters_sha256="hash-wrong",
        expected_reference_signature="sig-wrong",
        allow_asset_mismatch=True,
    )
    assert actor is not None


def test_checkpoint_accepts_joint_vel_scale_within_float_tolerance(tmp_path):
    path = write_checkpoint(
        tmp_path / "scale.pt", config=DEFAULT_CONFIG | {"joint_vel_scale": 0.2500000005}
    )
    actor = load_checkpoint_actor(path)
    assert actor is not None


def test_policy_rejects_bad_observations(tmp_path):
    path = write_checkpoint(tmp_path / "model.pt")
    policy = TorchPolicy.from_checkpoint(path)
    with pytest.raises(ValueError, match="observation shape"):
        policy.act(np.zeros(OBS_DIM - 1, dtype=np.float32))
    bad = np.zeros(OBS_DIM, dtype=np.float32)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        policy.act(bad)


def test_action_validation_clips_float32_tanh_rounding_and_rejects_range_errors():
    rounded = np.full(ACTION_DIM, 1.0000001, dtype=np.float32)
    rounded[0] = np.float32(-1.0000001)
    validated = _validate_action(rounded)
    assert validated.dtype == np.float32
    assert validated[0] == -1.0
    assert np.all(validated[1:] == 1.0)

    for bad in (
        np.full(ACTION_DIM, 1.001, dtype=np.float32),
        np.full(ACTION_DIM, -1.001, dtype=np.float32),
        np.zeros(ACTION_DIM - 1, dtype=np.float32),
    ):
        with pytest.raises(RuntimeError, match="out-of-range"):
            _validate_action(bad)
    nonfinite = np.zeros(ACTION_DIM, dtype=np.float32)
    nonfinite[0] = np.nan
    with pytest.raises(RuntimeError, match="out-of-range"):
        _validate_action(nonfinite)


def test_onnx_policy_clips_float32_tanh_rounding():
    class FakeSession:
        def run(self, outputs, feeds):
            return [np.full((1, ACTION_DIM), 1.0000001, dtype=np.float32)]

    policy = object.__new__(OnnxPolicy)
    policy.session = FakeSession()
    policy.input_name = "policy"
    policy.output_name = "action"
    action = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
    assert action.dtype == np.float32
    np.testing.assert_array_equal(action, np.ones(ACTION_DIM, dtype=np.float32))


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    import onnx
    from onnx.reference import ReferenceEvaluator

    path = write_checkpoint(
        tmp_path / "model.pt",
        actor_state=random_actor_state(3),
        ema_state=random_actor_state(7),
    )
    output = tmp_path / "model.onnx"
    max_difference = export_onnx(
        path,
        output,
        expected_parameters_sha256="hash-production",
        expected_reference_signature="sig-production",
    )
    assert max_difference <= 1e-5
    assert output.exists()
    model = onnx.load(str(output))
    assert [item.name for item in model.graph.input] == ["policy"]
    assert [item.name for item in model.graph.output] == ["action"]
    assert model.opset_import[0].version == 17

    rng = np.random.default_rng(11)
    observations = rng.standard_normal((5, OBS_DIM)).astype(np.float32)
    policy = TorchPolicy.from_checkpoint(path)
    expected = np.stack([policy.act(row) for row in observations])
    evaluator = ReferenceEvaluator(str(output))
    actual = np.asarray(evaluator.run(None, {"policy": observations})[0], dtype=np.float32)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_onnx_policy_requires_onnxruntime_when_absent(tmp_path):
    pytest.importorskip("onnx")
    if importlib.util.find_spec("onnxruntime") is not None:
        pytest.skip("onnxruntime is installed in this environment")
    with pytest.raises(RuntimeError, match="onnxruntime"):
        OnnxPolicy(tmp_path / "model.onnx")


def test_torch_policy_sets_single_cpu_thread(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        path = write_checkpoint(tmp_path / "model.pt")
        policy = TorchPolicy.from_checkpoint(path)
        assert torch.get_num_threads() == 1
        action = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
        assert action.shape == (ACTION_DIM,)
    finally:
        torch.set_num_threads(previous_threads)


def test_onnx_policy_uses_single_thread_session_options(monkeypatch, tmp_path):
    recorded = {}

    class FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None

    class FakeInput:
        name = "policy"

    class FakeOutput:
        name = "action"

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            recorded["path"] = path
            recorded["options"] = sess_options
            recorded["providers"] = providers

        def get_inputs(self):
            return [FakeInput()]

        def get_outputs(self):
            return [FakeOutput()]

        def run(self, outputs, feeds):
            return [np.zeros((1, ACTION_DIM), dtype=np.float32)]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = FakeSessionOptions
    fake_ort.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")

    policy = OnnxPolicy(model)

    options = recorded["options"]
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert recorded["path"] == str(model)
    assert recorded["providers"] == ["CPUExecutionProvider"]
    action = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
    assert action.shape == (ACTION_DIM,)
