# SPDX-License-Identifier: BSD-3-Clause
"""Hardware-free checks for the deployment CLI and shell wrapper."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unitree_dex5s_pen_spin.deploy.hand import HandState
from unitree_dex5s_pen_spin.deploy.obs import encode_pen_pose_6d
from unitree_dex5s_pen_spin.deploy.pose import PoseSample
from unitree_dex5s_pen_spin.deploy.reference import ClipReference
from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S
from unitree_dex5s_pen_spin.rl.networks import Actor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = REPO_ROOT / "scripts" / "deploy.sh"


class ProbeSignalGuard:
    instances = []

    def __init__(self):
        self._count = 0
        self.last_signal = None
        self.armed = False
        ProbeSignalGuard.instances.append(self)

    def __enter__(self):
        self.armed = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.armed = False
        return False

    @property
    def requested(self):
        return self._count > 0

    @property
    def immediate(self):
        return self._count >= 2

    def trigger(self, signum=2):
        self._count += 1
        self.last_signal = signum


class ProbeHand:
    instances = []

    def __init__(
        self,
        q=None,
        *,
        read_only=False,
        on_read=None,
        on_send=None,
        **kwargs,
    ):
        self.kwargs = kwargs
        self.read_only = read_only
        self.q = (
            np.zeros(len(DEX5S_JOINT_ORDER), dtype=np.float64)
            if q is None
            else np.asarray(q, dtype=np.float64).copy()
        )
        self.dq = np.zeros(len(DEX5S_JOINT_ORDER), dtype=np.float64)
        self.seq = 0
        self.sent = []
        self.released = False
        self.closed = False
        self.on_read = on_read
        self.on_send = on_send
        self.guard_on_release = None
        self.guard_on_close = None
        ProbeHand.instances.append(self)

    def connect(self, startup_timeout=5.0):
        self.startup_timeout = startup_timeout

    def read_fresh(self, last_seq=None, timeout=0.2):
        self.seq += 1
        state = HandState(
            q=self.q.copy(),
            dq=self.dq.copy(),
            tau=np.zeros(len(DEX5S_JOINT_ORDER)),
            temperatures_wire=np.full((len(DEX5S_JOINT_ORDER), 2), 36.0),
            max_temperature_c=36.0,
            seq=self.seq,
            stamp_mono=0.0,
        )
        if self.on_read is not None:
            self.on_read(self, self.seq)
        return state

    def send(self, target, kp=2.0, kd=0.1):
        array = np.asarray(target, dtype=np.float64).copy()
        self.sent.append({"target": array, "kp": kp, "kd": kd})
        self.q = array.copy()
        if self.on_send is not None:
            self.on_send(self, len(self.sent) - 1)

    def release(self):
        self.released = True
        if ProbeSignalGuard.instances:
            self.guard_on_release = ProbeSignalGuard.instances[-1].armed

    def close(self):
        self.closed = True
        if ProbeSignalGuard.instances:
            self.guard_on_close = ProbeSignalGuard.instances[-1].armed


def _load_deploy_module():
    spec = importlib.util.spec_from_file_location("deploy_cli_entry", REPO_ROOT / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cli():
    return _load_deploy_module()


def synthetic_reference():
    joint_pos = np.zeros((2, len(DEX5S_JOINT_ORDER)), dtype=np.float32)
    pose = np.array(
        [0.02, 0.10, 0.05, 0.0, 0.0, 0.0, 1.0], dtype=np.float32
    )
    object_pose = np.tile(pose, (2, 1))
    pen_features = np.stack(
        [encode_pen_pose_6d(row) for row in object_pose], axis=0
    ).astype(np.float32)
    link_pos = np.zeros((2, 21, 3), dtype=np.float32)
    command = np.concatenate(
        (joint_pos, pen_features, link_pos.reshape(2, -1)), axis=1
    ).astype(np.float32)
    return ClipReference(
        clip_id="clip_test",
        joint_pos=joint_pos,
        object_pose=object_pose,
        pen_features=pen_features,
        link_pos=link_pos,
        command=command,
    )


def constant_actor_state(value=0.2):
    actor = Actor(163, len(DEX5S_JOINT_ORDER))
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.net[6].bias.fill_(value)
        actor.norm.mean.zero_()
        actor.norm.var.fill_(1.0)
        actor.norm.count.fill_(1.0)
    return actor.state_dict()


def write_checkpoint(
    path,
    *,
    parameters_sha256="hash-test",
    reference_signature="sig-test",
    control_hz=50,
    action_alpha=0.3,
    joint_vel_scale=0.25,
):
    checkpoint = {
        "format_version": 4,
        "iteration": 1,
        "reference_signature": reference_signature,
        "joint_names": list(DEX5S_JOINT_ORDER),
        "config": {
            "control_hz": control_hz,
            "action_alpha": action_alpha,
            "joint_vel_scale": joint_vel_scale,
            "dex5s_parameters_sha256": parameters_sha256,
        },
        "modules": {"actor": constant_actor_state()},
        "actor_ema": None,
        "pad": torch.zeros(400_000),
    }
    torch.save(checkpoint, path)
    assert path.stat().st_size >= 1_000_000
    return path


def patch_bundle(
    monkeypatch,
    cli_module,
    *,
    reference=None,
    signature="sig-test",
    parameters_sha256="hash-test",
):
    reference = synthetic_reference() if reference is None else reference
    import unitree_dex5s_pen_spin.deploy.config as config_module

    limits = np.tile(np.array([-1.0, 1.0], dtype=np.float64), (22, 1))
    monkeypatch.setattr(
        cli_module,
        "_reference_bundle",
        lambda clip_id, parameters_path=None: (
            reference,
            signature,
            parameters_sha256,
        ),
    )
    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda parameters_path=None: limits,
    )
    return reference, signature, parameters_sha256, limits


def test_parser_defaults(cli):
    parser = cli.build_parser()
    check = parser.parse_args(["check", "--checkpoint", "model.pt"])
    assert check.command == "check"
    assert check.checkpoint == Path("model.pt")
    assert check.clip == "clip_002"
    assert check.pose_endpoint is None
    assert check.parameters_path is None
    assert check.allow_checkpoint_asset_mismatch is False

    run = parser.parse_args(["run", "--checkpoint", "model.pt"])
    assert run.command == "run"
    assert run.clip == "clip_002"
    assert run.pose_endpoint == "tcp://127.0.0.1:5565"
    assert run.frame_endpoint is None
    assert run.dds_interface == "lo"
    assert run.domain_id == 0
    assert run.sdk_path is None
    assert run.kp == 2.2
    assert run.kd == 0.08
    assert run.large_kp is None
    assert run.large_kd is None
    assert run.roll1_kp is None
    assert run.roll1_kd is None
    assert run.return_neutral is False
    assert run.engine == "torch"
    assert run.move_seconds == 2.0
    assert run.ease_seconds == 2.0
    assert run.hold_seconds == 2.0
    assert run.hold_ramp_seconds == 0.2
    assert run.hold_max_speed == 1.5
    assert run.max_tracking_lead == 0.40
    assert run.log is None
    assert run.temperature_limit == 120.0
    assert run.pose_max_age == 0.50
    assert run.parameters_path is None
    assert run.allow_checkpoint_asset_mismatch is False
    assert run.no_wait is False

    probe = parser.parse_args(["probe"])
    assert probe.command == "probe"
    assert probe.dds_interface == "lo"
    assert probe.domain_id == 0
    assert probe.sdk_path is None
    assert probe.read_only is False
    assert probe.joint is None
    assert probe.amplitude is None
    assert probe.confirm is False

    export = parser.parse_args(
        ["export-onnx", "--checkpoint", "a.pt", "--output", "b.onnx"]
    )
    assert export.command == "export-onnx"
    assert export.checkpoint == Path("a.pt")
    assert export.output == Path("b.onnx")
    assert export.parameters_path is None
    assert export.allow_checkpoint_asset_mismatch is False

    custom_run = parser.parse_args(
        [
            "run",
            "--checkpoint",
            "model.pt",
            "--parameters-path",
            "params.json",
            "--frame-endpoint",
            "tcp://127.0.0.1:5566",
            "--large-kp",
            "3.5",
            "--large-kd",
            "0.2",
            "--roll1-kp",
            "2.5",
            "--roll1-kd",
            "0.085",
            "--hold-seconds",
            "1.5",
            "--hold-ramp-seconds",
            "0.1",
            "--hold-max-speed",
            "1.2",
            "--max-tracking-lead",
            "0.3",
            "--log",
            "telemetry.npz",
            "--return-neutral",
        ]
    )
    assert custom_run.parameters_path == Path("params.json")
    assert custom_run.frame_endpoint == "tcp://127.0.0.1:5566"
    assert custom_run.large_kp == 3.5
    assert custom_run.large_kd == 0.2
    assert custom_run.roll1_kp == 2.5
    assert custom_run.roll1_kd == 0.085
    assert custom_run.hold_seconds == 1.5
    assert custom_run.hold_ramp_seconds == 0.1
    assert custom_run.hold_max_speed == 1.2
    assert custom_run.max_tracking_lead == 0.3
    assert custom_run.log == Path("telemetry.npz")
    assert custom_run.return_neutral is True
    custom_export = parser.parse_args(
        [
            "export-onnx",
            "--checkpoint",
            "a.pt",
            "--output",
            "b.onnx",
            "--parameters-path",
            "params.json",
        ]
    )
    assert custom_export.parameters_path == Path("params.json")


@pytest.mark.parametrize(
    "argv",
    [
        ["probe", "--joint", "right_thumb_pitch_joint", "--amplitude", "0.05"],
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
            "--read-only",
        ],
        ["probe", "--joint", "right_thumb_pitch_joint", "--confirm"],
        ["probe", "--amplitude", "0.05", "--confirm"],
        ["probe", "--confirm"],
        ["probe", "--joint", "unknown_joint", "--amplitude", "0.05", "--confirm"],
        ["probe", "--joint", "right_thumb_pitch_joint", "--amplitude", "0.5", "--confirm"],
        ["run", "--checkpoint", "model.pt", "--kp", "-1"],
        ["run", "--checkpoint", "model.pt", "--kd", "nan"],
        ["run", "--checkpoint", "model.pt", "--large-kp", "-0.1"],
        ["run", "--checkpoint", "model.pt", "--large-kd", "inf"],
        ["run", "--checkpoint", "model.pt", "--large-kp", "nan"],
        ["run", "--checkpoint", "model.pt", "--roll1-kp", "-0.1"],
        ["run", "--checkpoint", "model.pt", "--roll1-kd", "nan"],
        ["run", "--checkpoint", "model.pt", "--move-seconds", "0"],
        ["run", "--checkpoint", "model.pt", "--ease-seconds", "inf"],
        ["run", "--checkpoint", "model.pt", "--temperature-limit", "0"],
        ["run", "--checkpoint", "model.pt", "--temperature-limit", "120.1"],
        ["run", "--checkpoint", "model.pt", "--temperature-limit", "nan"],
        ["run", "--checkpoint", "model.pt", "--temperature-limit", "inf"],
        ["run", "--checkpoint", "model.pt", "--pose-max-age", "-0.1"],
        ["run", "--checkpoint", "model.pt", "--hold-seconds", "0"],
        ["run", "--checkpoint", "model.pt", "--hold-ramp-seconds", "-0.1"],
        ["run", "--checkpoint", "model.pt", "--hold-ramp-seconds", "inf"],
        ["run", "--checkpoint", "model.pt", "--hold-max-speed", "0"],
        ["run", "--checkpoint", "model.pt", "--max-tracking-lead", "-0.1"],
        ["run", "--checkpoint", "model.pt", "--max-tracking-lead", "nan"],
        ["run", "--checkpoint", "model.pt", "--domain-id", "-1"],
    ],
)
def test_cli_validation_errors(cli, argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_probe_refuses_motion_without_confirm(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "probe",
                "--joint",
                "right_thumb_pitch_joint",
                "--amplitude",
                "0.05",
            ]
        )
    assert exc.value.code == 2
    assert "--confirm" in capsys.readouterr().err


def test_check_success_prints_obs_dims(cli, tmp_path, monkeypatch, capsys):
    reference, signature, parameters_sha256, _ = patch_bundle(monkeypatch, cli)
    checkpoint = write_checkpoint(
        tmp_path / "model.pt",
        parameters_sha256=parameters_sha256,
        reference_signature=signature,
    )

    code = cli.main(["check", "--checkpoint", str(checkpoint), "--clip", "clip_test"])

    assert code == 0
    out = capsys.readouterr().out
    assert "obs_dim=163" in out
    assert "motion=91" in out and "joint_pos=22" in out and "joint_vel=22" in out
    assert "object_pose=6" in out and "last_action=22" in out
    assert signature in out
    assert "check: OK" in out


def test_check_failures_and_asset_mismatch_override(
    cli, tmp_path, monkeypatch, capsys
):
    reference, signature, parameters_sha256, _ = patch_bundle(monkeypatch, cli)

    pointer = tmp_path / "pointer.pt"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef\n"
        "size 123776611\n"
    )
    assert cli.main(["check", "--checkpoint", str(pointer)]) == 1
    assert "git lfs pull" in capsys.readouterr().err

    mismatch = write_checkpoint(
        tmp_path / "mismatch.pt",
        parameters_sha256="other-hash",
        reference_signature=signature,
    )
    assert cli.main(["check", "--checkpoint", str(mismatch)]) == 1
    assert "dex5s_parameters_sha256" in capsys.readouterr().err
    assert (
        cli.main(
            ["check", "--checkpoint", str(mismatch), "--allow-checkpoint-asset-mismatch"]
        )
        == 0
    )
    assert "check: OK" in capsys.readouterr().out

    monkeypatch.setattr(
        cli,
        "_reference_bundle",
        lambda clip_id, parameters_path=None: (_ for _ in ()).throw(
            ValueError("Reference signature mismatch")
        ),
    )
    valid = write_checkpoint(
        tmp_path / "valid.pt",
        parameters_sha256=parameters_sha256,
        reference_signature=signature,
    )
    assert cli.main(["check", "--checkpoint", str(valid)]) == 1
    assert "Reference signature" in capsys.readouterr().err


def test_load_reference_tables_matches_tracked_manifest(cli):
    from unitree_dex5s_pen_spin.deploy.reference import compute_reference_signature

    clips, signature, parameters_sha256 = cli._load_reference_tables()
    starts = json.loads((REPO_ROOT / "data" / "starts.json").read_text())
    assert len(clips) == 10
    assert signature == starts["reference_signature"]
    assert compute_reference_signature(clips) == signature
    expected_sha = hashlib.sha256(PRODUCTION_DEX5S.parameters_path.read_bytes()).hexdigest()
    assert parameters_sha256 == expected_sha


def test_check_pose_endpoint_placement_gate(cli, tmp_path, monkeypatch, capsys):
    reference, signature, parameters_sha256, _ = patch_bundle(monkeypatch, cli)
    checkpoint = write_checkpoint(
        tmp_path / "model.pt",
        parameters_sha256=parameters_sha256,
        reference_signature=signature,
    )
    import unitree_dex5s_pen_spin.deploy.pose as pose_module

    class FakeAdapter:
        sample = None
        instances = []
        fail_polls = 0

        def __init__(self, endpoint, clip, max_age=0.14, startup_timeout_s=1.0):
            self.endpoint = endpoint
            self.clip = clip
            self.max_age = max_age
            self.startup_timeout_s = startup_timeout_s
            self.closed = False
            self.poll_calls = 0
            FakeAdapter.instances.append(self)

        def connect(self):
            pass

        def poll(self, now=None, mono=None):
            self.poll_calls += 1
            if self.poll_calls <= FakeAdapter.fail_polls:
                raise pose_module.PoseTimeout("Waiting for a fresh FP5D pose")
            return self.sample

        def close(self):
            self.closed = True

    pose = reference.object_pose[0]
    FakeAdapter.sample = PoseSample(
        position=np.asarray(pose[:3], dtype=np.float32),
        quaternion=np.asarray(pose[3:], dtype=np.float64),
        timestamp=10.0,
        received=1.0,
    )
    monkeypatch.setattr(pose_module, "PoseAdapter", FakeAdapter)
    now = [10.01]
    clock = SimpleNamespace(
        time=lambda: now[0],
        monotonic=lambda: now[0],
        sleep=lambda seconds: None,
    )
    monkeypatch.setattr(cli, "time", clock)

    FakeAdapter.fail_polls = 1
    code = cli.main(
        [
            "check",
            "--checkpoint",
            str(checkpoint),
            "--clip",
            "clip_test",
            "--pose-endpoint",
            "tcp://127.0.0.1:5565",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Placement ok" in out
    assert "pose_age_ms=10ms" in out
    assert FakeAdapter.instances[-1].endpoint == "tcp://127.0.0.1:5565"
    assert FakeAdapter.instances[-1].clip is None
    assert FakeAdapter.instances[-1].startup_timeout_s == 5.0
    assert FakeAdapter.instances[-1].closed
    assert FakeAdapter.instances[-1].poll_calls == 2
    FakeAdapter.fail_polls = 0

    bad_position = np.asarray(pose[:3], dtype=np.float32) + np.array(
        [0.2, 0.0, 0.0], dtype=np.float32
    )
    FakeAdapter.sample = PoseSample(
        position=bad_position,
        quaternion=np.asarray(pose[3:], dtype=np.float64),
        timestamp=10.0,
        received=1.0,
    )
    code = cli.main(
        [
            "check",
            "--checkpoint",
            str(checkpoint),
            "--clip",
            "clip_test",
            "--pose-endpoint",
            "tcp://127.0.0.1:5565",
        ]
    )
    assert code == 1
    assert "Placement rejected" in capsys.readouterr().out


def test_check_first_pose_after_one_second_succeeds_with_forwarded_startup_timeout(
    cli, tmp_path, monkeypatch, capsys
):
    reference, signature, parameters_sha256, _ = patch_bundle(monkeypatch, cli)
    checkpoint = write_checkpoint(
        tmp_path / "model.pt",
        parameters_sha256=parameters_sha256,
        reference_signature=signature,
    )
    import unitree_dex5s_pen_spin.deploy.pose as pose_module

    pose = reference.object_pose[0]
    sample = PoseSample(
        position=np.asarray(pose[:3], dtype=np.float32),
        quaternion=np.asarray(pose[3:], dtype=np.float64),
        timestamp=10.0,
        received=1.0,
    )
    now = [0.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        time=lambda: 100.0 + now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + 0.1),
    )

    class StartupAdapter:
        instances = []

        def __init__(self, endpoint, clip, max_age=0.14, startup_timeout_s=1.0):
            self.clip = clip
            self.startup_timeout_s = startup_timeout_s
            self.max_age = max_age
            self.connected_at = None
            self.fault = None
            self.closed = False
            self.poll_calls = 0
            StartupAdapter.instances.append(self)

        def connect(self):
            self.connected_at = clock.monotonic()

        def poll(self, now=None, mono=None):
            self.poll_calls += 1
            if self.fault is not None:
                raise self.fault
            if mono - self.connected_at < 1.2:
                fault = pose_module.PoseTimeout("Waiting for a fresh FP5D pose")
                if mono - self.connected_at > self.startup_timeout_s:
                    self.fault = fault
                raise fault
            return sample

        def close(self):
            self.closed = True

    monkeypatch.setattr(pose_module, "PoseAdapter", StartupAdapter)
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "check",
            "--checkpoint",
            str(checkpoint),
            "--clip",
            "clip_test",
            "--pose-endpoint",
            "tcp://127.0.0.1:5565",
        ]
    )

    assert code == 0
    assert "Placement ok" in capsys.readouterr().out
    adapter = StartupAdapter.instances[-1]
    assert adapter.clip is None
    assert adapter.startup_timeout_s == 5.0
    assert adapter.poll_calls == 13
    assert adapter.closed


def test_probe_defaults_to_read_only(cli, monkeypatch, capsys):
    import unitree_dex5s_pen_spin.deploy.hand as hand_module

    instances = []

    class FakeHand:
        def __init__(self, *, read_only=False, **kwargs):
            self.kwargs = kwargs
            self.read_only = read_only
            self.connected = False
            self.closed = False
            self.released = False
            self.sent = []
            instances.append(self)

        def connect(self, startup_timeout=5.0):
            self.startup_timeout = startup_timeout
            self.connected = True

        def read_fresh(self, last_seq=None, timeout=0.2):
            assert last_seq is None
            self.timeout = timeout
            return HandState(
                q=np.zeros(22),
                dq=np.zeros(22),
                tau=np.zeros(22),
                temperatures_wire=np.full((22, 2), 36.0),
                max_temperature_c=36.0,
                seq=7,
                stamp_mono=0.0,
            )

        def send(self, *args, **kwargs):
            self.sent.append((args, kwargs))

        def release(self):
            self.released = True

        def close(self):
            self.closed = True

    monkeypatch.setattr(hand_module, "Dex5sDdsHand", FakeHand)

    code = cli.main(
        [
            "probe",
            "--dds-interface",
            "eth0",
            "--domain-id",
            "3",
            "--sdk-path",
            "/tmp/sdk",
        ]
    )

    assert code == 0
    assert len(instances) == 1
    hand = instances[0]
    assert hand.kwargs["interface"] == "eth0"
    assert hand.kwargs["domain_id"] == 3
    assert hand.kwargs["sdk_path"] == "/tmp/sdk"
    assert hand.read_only is True
    assert hand.connected and hand.closed
    assert not hand.released
    assert hand.sent == []
    out = capsys.readouterr().out
    assert "read-only" in out
    assert "22 motors" in out
    assert out.count("wire[") == 22
    for name in DEX5S_JOINT_ORDER:
        assert name in out

    code = cli.main(["probe", "--read-only"])
    assert code == 0
    assert len(instances) == 2
    explicit = instances[1]
    assert explicit.read_only is True
    assert explicit.connected and explicit.closed
    assert not explicit.released
    assert explicit.sent == []
    assert "read-only" in capsys.readouterr().out


def test_parser_rejects_flag_abbreviations(cli):
    parser = cli.build_parser()
    for argv in (
        ["probe", "--joint", "right_thumb_pitch_joint", "--amplitude", "0.05", "--c"],
        ["probe", "--joint", "right_thumb_pitch_joint", "--amplitude", "0.05", "--conf"],
        ["probe", "--read"],
        ["run", "--checkpoint", "model.pt", "--no-w"],
        ["check", "--checkpoint", "model.pt", "--allow"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(argv)
        assert exc.value.code == 2
    valid = parser.parse_args(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )
    assert valid.confirm is True


def test_probe_confirmed_single_joint_ease_wiring(cli, monkeypatch, capsys):
    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    instances = []

    class FakeHand:
        def __init__(self, *, read_only=False, **kwargs):
            self.kwargs = kwargs
            self.read_only = read_only
            self.q = np.zeros(22)
            self.seq = 0
            self.read_calls = 0
            self.sent = []
            self.released = False
            self.closed = False
            instances.append(self)

        def connect(self, startup_timeout=5.0):
            pass

        def read_fresh(self, last_seq=None, timeout=0.2):
            self.seq += 1
            self.read_calls += 1
            return HandState(
                q=self.q.copy(),
                dq=np.zeros(22),
                tau=np.zeros(22),
                temperatures_wire=np.full((22, 2), 36.0),
                max_temperature_c=36.0,
                seq=self.seq,
                stamp_mono=0.0,
            )

        def send(self, target, kp=2.0, kd=0.1):
            array = np.asarray(target, dtype=np.float64).copy()
            self.sent.append({"target": array, "kp": kp, "kd": kd})
            self.q = array

        def release(self):
            self.released = True

        def close(self):
            self.closed = True

    class SafeGuard:
        requested = False
        immediate = False
        last_signal = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(hand_module, "Dex5sDdsHand", FakeHand)
    monkeypatch.setattr(safety_module, "SignalGuard", SafeGuard)
    now = [0.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 0
    hand = instances[0]
    assert hand.read_only is False
    assert hand.released and hand.closed
    assert hand.read_calls == 102
    assert len(hand.sent) == 102
    targets = np.stack([item["target"] for item in hand.sent])
    np.testing.assert_allclose(targets[0], np.zeros(22))
    np.testing.assert_allclose(targets[-1], np.zeros(22))
    np.testing.assert_allclose(targets.max(axis=0)[0], 0.05, atol=1e-6)
    assert np.allclose(targets[:, 1:], 0.0)
    assert all(item["kp"] == 2.2 and item["kd"] == 0.08 for item in hand.sent)
    assert "returned to start" in capsys.readouterr().out


def test_probe_refuses_measured_joints_outside_limits(cli, monkeypatch, capsys):
    import functools

    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    q = np.zeros(22)
    q[7] = 1.10
    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(
        hand_module, "Dex5sDdsHand", functools.partial(ProbeHand, q=q)
    )
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 1
    hand = ProbeHand.instances[0]
    assert hand.sent == []
    assert hand.released is False
    assert hand.closed is True
    err = capsys.readouterr().err
    assert "outside command limits" in err
    assert "right_index_finger_roll2_joint" in err


def test_probe_rejects_peak_target_before_energizing(
    cli, monkeypatch, capsys
):
    import functools

    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    monkeypatch.setattr(hand_module, "Dex5sDdsHand", ProbeHand)
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)

    limits = np.tile(np.array([-1.0, 1.0]), (22, 1))
    limits[0] = [-1.57, 0.0]
    monkeypatch.setattr(
        config_module, "load_command_limits", lambda: limits
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "probe",
                "--joint",
                "right_thumb_pitch_joint",
                "--amplitude",
                "0.05",
                "--confirm",
            ]
        )
    assert exc.value.code == 2
    hand = ProbeHand.instances[0]
    assert hand.sent == []
    assert hand.released is False
    assert hand.closed is True
    err = capsys.readouterr().err
    assert "Probe target for right_thumb_pitch_joint" in err
    assert "+0.050" in err

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    q = np.zeros(22)
    q[0] = 0.98
    monkeypatch.setattr(
        hand_module, "Dex5sDdsHand", functools.partial(ProbeHand, q=q)
    )
    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "probe",
                "--joint",
                "right_thumb_pitch_joint",
                "--amplitude",
                "0.05",
                "--confirm",
            ]
        )
    assert exc.value.code == 2
    hand = ProbeHand.instances[0]
    assert hand.sent == []
    assert hand.released is False
    assert hand.closed is True
    assert "+1.030" in capsys.readouterr().err


def test_probe_holds_other_joints_at_measured_start(cli, monkeypatch, capsys):
    import functools

    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    q = np.linspace(-0.3, 0.4, 22)
    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(
        hand_module, "Dex5sDdsHand", functools.partial(ProbeHand, q=q)
    )
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    now = [0.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_index_finger_roll1_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 0
    hand = ProbeHand.instances[0]
    assert hand.read_only is False
    assert hand.released and hand.closed
    assert hand.guard_on_release is True
    assert hand.guard_on_close is True
    assert len(hand.sent) == 102
    targets = np.stack([item["target"] for item in hand.sent])
    np.testing.assert_allclose(targets[0], q, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(targets[-1], q, atol=0.0, rtol=0.0)
    for index in range(22):
        if index == 5:
            continue
        np.testing.assert_allclose(targets[:, index], q[index], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        targets.max(axis=0)[5], q[5] + 0.05, atol=1e-9, rtol=0.0
    )
    np.testing.assert_allclose(
        targets.min(axis=0)[5], q[5], atol=1e-9, rtol=0.0
    )
    assert "returned to start" in capsys.readouterr().out


def test_probe_second_signal_during_tick_stops_without_extra_command(
    cli, monkeypatch, capsys
):
    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()

    def on_read(hand, seq):
        if seq == 4:
            guard = ProbeSignalGuard.instances[0]
            guard.trigger(2)
            guard.trigger(15)

    def build_hand(**kwargs):
        return ProbeHand(on_read=on_read, **kwargs)

    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(hand_module, "Dex5sDdsHand", build_hand)
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 1
    hand = ProbeHand.instances[0]
    assert len(hand.sent) == 3
    assert hand.released and hand.closed
    assert ProbeSignalGuard.instances[0].armed is False
    assert "immediate release requested" in capsys.readouterr().out


def test_probe_first_signal_returns_to_start(cli, monkeypatch, capsys):
    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    q = np.zeros(22)

    def on_read(hand, seq):
        if seq == 4:
            ProbeSignalGuard.instances[0].trigger(2)

    def build_hand(**kwargs):
        return ProbeHand(q=q, on_read=on_read, **kwargs)

    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(hand_module, "Dex5sDdsHand", build_hand)
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    now = [0.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 1
    hand = ProbeHand.instances[0]
    assert len(hand.sent) == 3 + 51
    np.testing.assert_allclose(hand.sent[-1]["target"], q, atol=1e-9, rtol=0.0)
    assert hand.released and hand.closed
    assert "signal received; returned to start" in capsys.readouterr().out


def test_probe_signal_guard_stays_active_through_release_and_close(
    cli, monkeypatch, capsys
):
    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(hand_module, "Dex5sDdsHand", ProbeHand)
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 0
    hand = ProbeHand.instances[0]
    assert hand.released and hand.closed
    assert hand.guard_on_release is True
    assert hand.guard_on_close is True
    assert ProbeSignalGuard.instances[0].armed is False
    capsys.readouterr()

    code = cli.main(["probe", "--read-only"])
    assert code == 0
    hand = ProbeHand.instances[1]
    assert hand.read_only is True
    assert hand.released is False
    assert hand.closed is True
    assert hand.guard_on_release is None
    assert hand.guard_on_close is True
    assert ProbeSignalGuard.instances[1].armed is False


def test_export_onnx_wiring(cli, tmp_path, monkeypatch, capsys):
    import unitree_dex5s_pen_spin.deploy.policy as policy_module

    calls = []

    def fake_export(checkpoint, output, **kwargs):
        calls.append((checkpoint, output, kwargs))
        return 2.5e-6

    params = tmp_path / "params.json"
    params.write_text("{}")
    seen_params = []

    def fake_load_reference_tables(parameters_path=None):
        seen_params.append(parameters_path)
        return [], "sig-export", "hash-export"

    monkeypatch.setattr(cli, "_load_reference_tables", fake_load_reference_tables)
    monkeypatch.setattr(policy_module, "export_onnx", fake_export)
    checkpoint = tmp_path / "in.pt"
    checkpoint.write_bytes(b"placeholder")
    output = tmp_path / "out.onnx"

    code = cli.main(
        [
            "export-onnx",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--allow-checkpoint-asset-mismatch",
            "--parameters-path",
            str(params),
        ]
    )

    assert code == 0
    assert len(calls) == 1
    called_checkpoint, called_output, kwargs = calls[0]
    assert called_checkpoint == checkpoint
    assert called_output == output
    assert kwargs == {
        "expected_parameters_sha256": "hash-export",
        "expected_reference_signature": "sig-export",
        "allow_asset_mismatch": True,
    }
    assert seen_params == [params]
    out = capsys.readouterr().out
    assert "exported" in out and "2.500e-06" in out

    assert (
        cli.main(
            ["export-onnx", "--checkpoint", str(checkpoint), "--output", str(output)]
        )
        == 0
    )
    assert seen_params[-1] is None
    assert calls[-1][2]["allow_asset_mismatch"] is False


def test_deploy_package_import_is_lazy():
    code = (
        "import sys\n"
        "import unitree_dex5s_pen_spin.deploy as deploy\n"
        "for name in ('torch', 'zmq', 'onnxruntime', 'unitree_sdk2py'):\n"
        "    assert name not in sys.modules, name\n"
        "assert deploy.DeploymentLoop is not None\n"
        "for name in ('zmq', 'onnxruntime', 'unitree_sdk2py'):\n"
        "    assert name not in sys.modules, name\n"
        "print(len(deploy.__all__))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) > 0


def test_deploy_script_syntax_and_wrapper_help():
    assert os.access(DEPLOY_SCRIPT, os.X_OK)
    syntax = subprocess.run(
        ["bash", "-n", str(DEPLOY_SCRIPT)], capture_output=True, text=True
    )
    assert syntax.returncode == 0, syntax.stderr
    text = DEPLOY_SCRIPT.read_text()
    assert "DEPLOY_PYTHON=${DEPLOY_PYTHON:-python}" in text
    assert 'PYTHONPATH="$ROOT/src' in text
    assert 'exec "$DEPLOY_PYTHON" "$ROOT/deploy.py" "$@"' in text

    env = dict(os.environ)
    env["DEPLOY_PYTHON"] = sys.executable
    help_run = subprocess.run(
        [str(DEPLOY_SCRIPT), "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert help_run.returncode == 0, help_run.stderr
    for command in ("check", "probe", "run", "export-onnx"):
        assert command in help_run.stdout


def test_run_forwards_parameters_path(cli, tmp_path, monkeypatch, capsys):
    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.loop as loop_module
    import unitree_dex5s_pen_spin.deploy.policy as policy_module
    import unitree_dex5s_pen_spin.deploy.pose as pose_module

    reference = synthetic_reference()
    params = tmp_path / "params.json"
    params.write_text("{}")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"fake")
    seen = {}

    def fake_bundle(clip_id, parameters_path=None):
        seen["bundle"] = (clip_id, parameters_path)
        return reference, "sig-test", "hash-test"

    def fake_limits(parameters_path=None):
        seen["limits"] = parameters_path
        return np.tile(np.array([-1.0, 1.0], dtype=np.float64), (22, 1))

    class FakePolicy:
        @classmethod
        def from_checkpoint(cls, checkpoint_path, **kwargs):
            seen["policy"] = (checkpoint_path, kwargs)
            return cls()

        def act(self, obs):
            return np.zeros(22, dtype=np.float32)

    class FakeHand:
        def __init__(self, **kwargs):
            seen["hand"] = kwargs

    class FakePose:
        def __init__(self, endpoint, clip, max_age=0.14, startup_timeout_s=1.0):
            seen["pose"] = (endpoint, clip, max_age, startup_timeout_s)

    class FakeLoop:
        def __init__(self, config, selected, limits, policy, hand, pose, **kwargs):
            seen["loop"] = (
                config.clip,
                config.wait_for_confirmation,
                config.frame_endpoint,
                selected.clip_id,
                config.kp,
                config.kd,
                config.large_kp,
                config.large_kd,
                config.roll1_kp,
                config.roll1_kd,
                config.return_to_neutral,
            )
            seen["loop_extra"] = (
                config.hold_s,
                config.hold_ramp_s,
                config.hold_max_speed_rad_s,
                config.max_tracking_lead_rad,
                config.log_path,
            )

        def run(self):
            return loop_module.LoopResult(
                state=loop_module.DeploymentState.DONE,
                fault=None,
                reason="clip complete",
                policy_ticks=7,
            )

    monkeypatch.setattr(cli, "_reference_bundle", fake_bundle)
    monkeypatch.setattr(config_module, "load_command_limits", fake_limits)
    monkeypatch.setattr(policy_module, "TorchPolicy", FakePolicy)
    monkeypatch.setattr(hand_module, "Dex5sDdsHand", FakeHand)
    monkeypatch.setattr(pose_module, "PoseAdapter", FakePose)
    monkeypatch.setattr(loop_module, "DeploymentLoop", FakeLoop)

    code = cli.main(
        [
            "run",
            "--checkpoint",
            str(checkpoint),
            "--clip",
            "clip_test",
            "--parameters-path",
            str(params),
            "--frame-endpoint",
            "tcp://127.0.0.1:5566",
            "--no-wait",
        ]
    )

    assert code == 0
    assert seen["bundle"] == ("clip_test", params)
    assert seen["limits"] == params
    assert seen["policy"][0] == checkpoint
    assert seen["pose"] == ("tcp://127.0.0.1:5565", None, 0.50, 5.0)
    assert seen["loop"] == (
        "clip_test",
        False,
        "tcp://127.0.0.1:5566",
        "clip_test",
        2.2,
        0.08,
        None,
        None,
        None,
        None,
        False,
    )
    assert seen["loop_extra"] == (2.0, 0.2, 1.5, 0.4, None)
    out = capsys.readouterr().out
    assert "policy_ticks=7" in out
    assert "startup: +" in out
    assert "loading reference and policy" in out

    seen.clear()
    code = cli.main(["run", "--checkpoint", str(checkpoint), "--clip", "clip_test"])
    assert code == 0
    assert seen["loop"] == (
        "clip_test",
        True,
        None,
        "clip_test",
        2.2,
        0.08,
        None,
        None,
        None,
        None,
        False,
    )

    seen.clear()
    code = cli.main(
        [
            "run",
            "--checkpoint",
            str(checkpoint),
            "--clip",
            "clip_test",
            "--kp",
            "1.5",
            "--kd",
            "0.05",
            "--large-kp",
            "3.5",
            "--large-kd",
            "0.2",
            "--roll1-kp",
            "2.5",
            "--roll1-kd",
            "0.085",
            "--return-neutral",
        ]
    )
    assert code == 0
    assert seen["loop"] == (
        "clip_test",
        True,
        None,
        "clip_test",
        1.5,
        0.05,
        3.5,
        0.2,
        2.5,
        0.085,
        True,
    )

    seen.clear()
    log_path = tmp_path / "run.npz"
    code = cli.main(
        [
            "run",
            "--checkpoint",
            str(checkpoint),
            "--clip",
            "clip_test",
            "--hold-seconds",
            "1.5",
            "--hold-ramp-seconds",
            "0.1",
            "--hold-max-speed",
            "1.2",
            "--max-tracking-lead",
            "0",
            "--log",
            str(log_path),
        ]
    )
    assert code == 0
    assert seen["loop_extra"] == (1.5, 0.1, 1.2, 0.0, log_path)


def test_probe_blocked_write_250ms_triggers_loop_overrun(cli, monkeypatch, capsys):
    import functools

    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    now = [0.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        sleep=lambda duration: now.__setitem__(0, now[0] + max(0.0, float(duration))),
    )

    def on_send(hand, index):
        if index == 0:
            now[0] += 0.25

    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(
        hand_module,
        "Dex5sDdsHand",
        functools.partial(ProbeHand, on_send=on_send),
    )
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 1
    hand = ProbeHand.instances[0]
    assert len(hand.sent) == 1
    assert hand.released and hand.closed
    err = capsys.readouterr().err
    assert "error:" in err and "deadline" in err


def test_probe_90ms_stall_does_not_fire_catch_up_burst(
    cli, monkeypatch, capsys
):
    import functools

    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    now = [0.0]
    sleep_calls = [0]
    send_times = []

    def sleep(duration):
        sleep_calls[0] += 1
        now[0] += max(0.0, float(duration))
        if sleep_calls[0] == 1:
            now[0] += 0.09

    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)

    def on_send(hand, index):
        send_times.append(now[0])

    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(
        hand_module,
        "Dex5sDdsHand",
        functools.partial(ProbeHand, on_send=on_send),
    )
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.05",
            "--confirm",
        ]
    )

    assert code == 0
    hand = ProbeHand.instances[0]
    assert len(hand.sent) == 102
    assert len(send_times) == 102
    assert np.all(np.diff(send_times) >= 0.02 - 1e-9)
    assert send_times[1] - send_times[0] == pytest.approx(0.11)
    assert send_times[2] - send_times[1] == pytest.approx(0.02)
    assert "returned to start" in capsys.readouterr().out


def test_probe_passes_actual_elapsed_dt_to_target_guard(cli, monkeypatch, capsys):
    import functools

    import unitree_dex5s_pen_spin.deploy.config as config_module
    import unitree_dex5s_pen_spin.deploy.hand as hand_module
    import unitree_dex5s_pen_spin.deploy.safety as safety_module

    ProbeHand.instances.clear()
    ProbeSignalGuard.instances.clear()
    now = [0.0]
    send_times = []
    clock = SimpleNamespace(
        monotonic=lambda: now[0],
        sleep=lambda duration: now.__setitem__(0, now[0] + 0.0005),
    )

    def on_send(hand, index):
        send_times.append(now[0])

    monkeypatch.setattr(
        config_module,
        "load_command_limits",
        lambda: np.tile(np.array([-1.0, 1.0]), (22, 1)),
    )
    monkeypatch.setattr(
        hand_module,
        "Dex5sDdsHand",
        functools.partial(ProbeHand, on_send=on_send),
    )
    monkeypatch.setattr(safety_module, "SignalGuard", ProbeSignalGuard)
    monkeypatch.setattr(cli, "time", clock)

    code = cli.main(
        [
            "probe",
            "--joint",
            "right_thumb_pitch_joint",
            "--amplitude",
            "0.2",
            "--confirm",
        ]
    )

    assert code == 0
    hand = ProbeHand.instances[0]
    assert len(hand.sent) == 102
    targets = np.stack([item["target"] for item in hand.sent])
    index = DEX5S_JOINT_ORDER.index("right_thumb_pitch_joint")
    elapsed = np.diff(np.asarray(send_times))
    assert np.all(elapsed > 0)
    rates = np.abs(np.diff(targets[:, index])) / elapsed
    assert float(np.max(rates)) <= 8.0 + 1e-9
    assert "returned to start" in capsys.readouterr().out
