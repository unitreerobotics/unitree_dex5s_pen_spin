# SPDX-License-Identifier: BSD-3-Clause
"""Hardware-free checks for FP5D pose validation, axis signs, and placement."""

from collections import deque

import numpy as np
import pytest

import unitree_dex5s_pen_spin.deploy.pose as pose_module
from unitree_dex5s_pen_spin.deploy.pose import (
    AxisSignResolver,
    PlacementGate,
    PoseAdapter,
    PoseFault,
    PoseSample,
    PoseTimeout,
)
from unitree_dex5s_pen_spin.deploy.safety import SafetyFault


class FakeSocket:
    def __init__(self, messages=()):
        self.messages = deque(messages)
        self.closed = False
        self.close_args = None

    def recv_json(self, flags=0):
        if not self.messages:
            return pose_module._NO_MESSAGE
        return self.messages.popleft()

    def close(self, linger=0):
        self.closed = True
        self.close_args = linger


def xyzw_about_z(angle_deg):
    angle = np.radians(angle_deg) / 2.0
    return np.array([0.0, 0.0, np.sin(angle), np.cos(angle)], dtype=np.float64)


def xyzw_to_wxyz(quaternion):
    return np.roll(quaternion, 1)


def pose_message(
    stamp,
    *,
    position=(0.02, 0.10, 0.05),
    quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    clip="clip_002",
    frame="palm_link",
    order="wxyz",
    valid=True,
    mode=None,
):
    message = {
        "timestamp": stamp,
        "clip": clip,
        "frame": frame,
        "quaternion_order": order,
        "valid": valid,
        "pen": {
            "position": list(position),
            "quaternion": xyzw_to_wxyz(np.asarray(quaternion_xyzw, dtype=np.float64)).tolist(),
        },
    }
    if mode is not None:
        message["mode"] = mode
    return message


def make_sample(position, quaternion_xyzw, timestamp=10.0, received=1.0):
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    quaternion = quaternion / np.linalg.norm(quaternion)
    return PoseSample(
        position=np.asarray(position, dtype=np.float32),
        quaternion=quaternion,
        timestamp=timestamp,
        received=received,
    )


def test_adapter_converts_wxyz_once_and_holds_fresh_sample():
    quaternion = xyzw_about_z(30.0)
    socket = FakeSocket(
        [pose_message(10.0, position=(0.02, 0.10, 0.05), quaternion_xyzw=quaternion)]
    )
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    assert adapter.max_age == pytest.approx(0.50)
    sample = adapter.poll(now=10.01, mono=1.0)
    assert sample.timestamp == 10.0
    assert sample.received == 1.0
    assert sample.position.dtype == np.float64
    np.testing.assert_array_equal(
        sample.position, np.array([0.02, 0.10, 0.05], dtype=np.float64)
    )
    np.testing.assert_allclose(sample.quaternion, quaternion, atol=1e-12)
    np.testing.assert_allclose(
        sample.axis,
        [np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        sample.pose_xyzw,
        np.r_[np.asarray([0.02, 0.10, 0.05], dtype=np.float32).astype(np.float64), quaternion],
        atol=1e-7,
    )
    held = adapter.latest(now=10.12, mono=1.10)
    assert held is sample
    assert sample.mode == ""


def test_adapter_records_optional_mode_and_preserves_it_through_axis_resolution():
    socket = FakeSocket([pose_message(10.0, mode="cylinder")])
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    sample = adapter.poll(now=10.01, mono=1.0)
    assert sample.mode == "cylinder"
    resolved = AxisSignResolver().resolve_sample(
        sample,
        reference_axis=sample.axis,
        stamp=sample.received,
    )
    assert resolved.mode == "cylinder"
    assert resolved.timestamp == sample.timestamp
    assert resolved.received == sample.received


@pytest.mark.parametrize(
    "bad",
    [
        pose_message(10.0, frame="camera"),
        pose_message(10.0, order="xyzw"),
        pose_message(10.0, clip="clip_001"),
        pose_message(10.2),
        pose_message(np.nan),
        pose_message(10.0, position=(0.0, np.nan, 0.0)),
        pose_message(10.0, quaternion_xyzw=(0.0, 0.0, 0.0, 0.0)),
        pose_message(10.0, quaternion_xyzw=(0.0, 0.0, np.nan, 1.0)),
        {"frame": "palm_link", "quaternion_order": "wxyz", "clip": "clip_002", "timestamp": 10.0, "valid": True},
        ["not", "a", "dict"],
        None,
        pose_message(10**400),
    ],
)
def test_adapter_protocol_faults_are_rejected_and_latched(bad):
    socket = FakeSocket([bad, pose_message(10.05)])
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    with pytest.raises(PoseFault) as first:
        adapter.poll(now=10.1, mono=1.0)
    assert not isinstance(first.value, PoseTimeout)
    assert adapter.fault is first.value
    with pytest.raises(PoseFault) as second:
        adapter.poll(now=10.1, mono=1.01)
    assert second.value is first.value
    assert len(socket.messages) == 1


def test_adapter_skips_stale_packet_without_latching():
    socket = FakeSocket([pose_message(9.5), pose_message(10.05)])
    adapter = PoseAdapter(
        "inproc://fp5d_test", "clip_002", socket=socket, startup_timeout_s=1.0
    )
    with pytest.raises(PoseTimeout, match=r"600 ms > 500 ms"):
        adapter.poll(now=10.1, mono=1.0)
    assert adapter.fault is None
    assert adapter.sample is None
    sample = adapter.poll(now=10.1, mono=1.05)
    assert sample.timestamp == 10.05
    assert adapter._last_stale_age is None

    socket = FakeSocket([pose_message(10.0), pose_message(9.5)])
    adapter = PoseAdapter(
        "inproc://fp5d_test", "clip_002", socket=socket, max_age=0.14
    )
    sample = adapter.poll(now=10.0, mono=1.0)
    assert adapter.poll(now=10.05, mono=1.05) is sample
    assert adapter.fault is None
    with pytest.raises(PoseTimeout, match="200 ms") as expired:
        adapter.poll(now=10.2, mono=1.2)
    assert adapter.fault is expired.value


def test_adapter_clip_none_accepts_any_clip_label():
    socket = FakeSocket(
        [
            pose_message(10.0, clip="clip_008"),
            pose_message(10.05, clip="clip_002"),
        ]
    )
    adapter = PoseAdapter("inproc://fp5d_test", clip=None, socket=socket)
    assert adapter.clip is None
    assert adapter.poll(now=10.0, mono=1.0).timestamp == 10.0
    assert adapter.poll(now=10.05, mono=1.05).timestamp == 10.05
    assert adapter.fault is None

    strict = PoseAdapter(
        "inproc://fp5d_test",
        "clip_002",
        socket=FakeSocket([pose_message(10.0, clip="clip_001")]),
    )
    with pytest.raises(PoseFault, match="clip_002") as raised:
        strict.poll(now=10.0, mono=1.0)
    assert not isinstance(raised.value, PoseTimeout)
    assert strict.fault is raised.value


def test_adapter_ignores_invalid_and_non_monotonic_messages():
    socket = FakeSocket(
        [
            pose_message(10.0, position=(0.01, 0.02, 0.03)),
            pose_message(10.05, position=(0.9, 0.9, 0.9), valid=False),
            pose_message(9.99, position=(0.8, 0.8, 0.8)),
            pose_message(10.0, position=(0.7, 0.7, 0.7)),
        ]
    )
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    sample = adapter.poll(now=10.0, mono=1.0)
    assert sample.timestamp == 10.0
    for step in range(3):
        held = adapter.poll(now=10.05 + 0.01 * step, mono=1.05 + 0.01 * step)
        assert held is sample
        assert held.timestamp == 10.0
        assert held.received == 1.0
    np.testing.assert_allclose(adapter.poll(now=10.139, mono=1.139).position, [0.01, 0.02, 0.03])


def test_adapter_dropout_holds_then_times_out_by_wall_and_monotonic_age():
    good = pose_message(10.0)
    adapter = PoseAdapter(
        "inproc://fp5d_test", "clip_002", socket=FakeSocket([good]), max_age=0.14
    )
    sample = adapter.poll(now=10.0, mono=1.0)
    assert adapter.poll(now=10.13, mono=1.13) is sample
    with pytest.raises(PoseTimeout):
        adapter.poll(now=10.141, mono=1.10)

    adapter = PoseAdapter(
        "inproc://fp5d_test", "clip_002", socket=FakeSocket([good]), max_age=0.14
    )
    sample = adapter.poll(now=10.0, mono=1.0)
    with pytest.raises(PoseTimeout):
        adapter.poll(now=10.05, mono=1.141)

    empty = PoseAdapter(
        "inproc://fp5d_test", "clip_002", socket=FakeSocket(), startup_timeout_s=0.5
    )
    with pytest.raises(PoseTimeout, match="Waiting"):
        empty.poll(now=10.0, mono=1.0)
    assert empty.sample is None
    assert empty.fault is None
    with pytest.raises(PoseTimeout, match="Waiting"):
        empty.poll(now=10.6, mono=1.6)
    assert empty.sample is None
    assert isinstance(empty.fault, PoseTimeout)
    assert issubclass(PoseTimeout, PoseFault)
    assert issubclass(PoseFault, SafetyFault)


def test_adapter_startup_grace_allows_delayed_first_frame():
    socket = FakeSocket()
    adapter = PoseAdapter(
        "inproc://fp5d_test",
        "clip_002",
        socket=socket,
        startup_timeout_s=1.0,
        max_age=0.14,
    )
    with pytest.raises(PoseTimeout, match="Waiting"):
        adapter.poll(now=10.0, mono=1.0)
    assert adapter.fault is None
    socket.messages.append(pose_message(10.033))
    sample = adapter.poll(now=10.033, mono=1.033)
    assert adapter.fault is None
    assert sample.timestamp == 10.033
    with pytest.raises(PoseTimeout, match="No fresh"):
        adapter.poll(now=10.174, mono=1.174)
    assert isinstance(adapter.fault, PoseTimeout)


def test_adapter_json_null_is_protocol_fault_not_empty_poll():
    socket = FakeSocket([pose_message(10.0), None, pose_message(10.05)])
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    sample = adapter.poll(now=10.0, mono=1.0)
    assert sample.timestamp == 10.0
    with pytest.raises(PoseFault) as raised:
        adapter.poll(now=10.02, mono=1.02)
    assert not isinstance(raised.value, PoseTimeout)
    assert adapter.fault is raised.value
    assert adapter.sample is sample
    assert len(socket.messages) == 1


@pytest.mark.parametrize(
    "field",
    [
        "position",
        "quaternion",
    ],
)
def test_adapter_latches_overflow_conversion_errors(field):
    message = pose_message(10.0)
    if field == "position":
        message["pen"]["position"] = [10**400, 0.0, 0.0]
    else:
        message["pen"]["quaternion"] = [10**400, 0.0, 0.0, 1.0]
    socket = FakeSocket([message, pose_message(10.05)])
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    with pytest.raises(PoseFault) as raised:
        adapter.poll(now=10.0, mono=1.0)
    assert not isinstance(raised.value, PoseTimeout)
    assert adapter.fault is raised.value
    assert adapter.sample is None
    assert len(socket.messages) == 1


def test_adapter_wraps_receive_decode_errors():
    class BrokenSocket(FakeSocket):
        def recv_json(self, flags=0):
            raise ValueError("invalid JSON")

    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=BrokenSocket())
    with pytest.raises(PoseFault, match="Malformed"):
        adapter.poll(now=10.0, mono=1.0)
    assert isinstance(adapter.fault, PoseFault)


def test_adapter_validation_and_close():
    with pytest.raises(ValueError):
        PoseAdapter("inproc://fp5d_test", "clip_002", max_age=0.0)
    with pytest.raises(ValueError):
        PoseAdapter("inproc://fp5d_test", "clip_002", max_age=np.nan)
    with pytest.raises(ValueError):
        PoseAdapter("inproc://fp5d_test", "clip_002", startup_timeout_s=0.0)
    with pytest.raises(ValueError):
        PoseAdapter("inproc://fp5d_test", "clip_002", startup_timeout_s=np.nan)
    socket = FakeSocket()
    with PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket) as adapter:
        assert adapter is not None
    assert socket.closed
    assert socket.close_args == 0


def test_axis_sign_resolver_initial_continuity_reacquire_and_reset():
    with pytest.raises(ValueError):
        AxisSignResolver(reset_gap_s=-0.1)
    with pytest.raises(ValueError):
        AxisSignResolver(reset_gap_s=np.nan)
    resolver = AxisSignResolver(reset_gap_s=0.3)
    with pytest.raises(ValueError):
        resolver.resolve([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        resolver.resolve([0.0, 0.0, 0.0], reference_axis=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        resolver.resolve([np.nan, 0.0, 0.0], reference_axis=[1.0, 0.0, 0.0])

    np.testing.assert_allclose(
        resolver.resolve([1.0, 0.0, 0.0], reference_axis=[-1.0, 0.0, 0.0], stamp=1.0),
        [-1.0, 0.0, 0.0],
    )
    # Observer branch flip during continuous tracking is countered by continuity.
    np.testing.assert_allclose(
        resolver.resolve([1.0, 0.0, 0.0], stamp=1.1),
        [-1.0, 0.0, 0.0],
    )
    tilted = np.array([-np.cos(0.2), np.sin(0.2), 0.0])
    np.testing.assert_allclose(resolver.resolve(tilted, stamp=1.15), tilted)
    # Reference axis is ignored during continuous tracking inside the gap.
    np.testing.assert_allclose(
        resolver.resolve([1.0, 0.0, 0.0], reference_axis=[-1.0, 0.0, 0.0], stamp=1.2),
        [-1.0, 0.0, 0.0],
    )
    # A gap longer than reset_gap_s reacquires from the current reference axis.
    np.testing.assert_allclose(
        resolver.resolve([1.0, 0.0, 0.0], reference_axis=[1.0, 0.0, 0.0], stamp=1.55),
        [1.0, 0.0, 0.0],
    )
    resolver.reset()
    np.testing.assert_allclose(
        resolver.resolve([1.0, 0.0, 0.0], reference_axis=[-1.0, 0.0, 0.0], stamp=1.6),
        [-1.0, 0.0, 0.0],
    )


def test_axis_sign_resolver_orients_pose_sample():
    resolver = AxisSignResolver()
    sample = make_sample((0.03, 0.10, 0.06), xyzw_about_z(10.0))
    raw_axis = sample.axis
    reference_axis = -raw_axis
    resolved = resolver.resolve_sample(sample, reference_axis=reference_axis)
    np.testing.assert_allclose(resolved.axis, -raw_axis, atol=1e-12)
    np.testing.assert_allclose(resolved.position, sample.position)
    assert resolved.timestamp == sample.timestamp
    assert resolved.received == sample.received
    np.testing.assert_allclose(np.linalg.norm(resolved.quaternion), 1.0)
    with pytest.raises(ValueError, match="parallel"):
        sample.with_axis([0.0, 1.0, 0.0])


def test_placement_gate_passes_rejects_and_resolves_reversed_pen():
    reference_quaternion = xyzw_about_z(30.0)
    reference_pose = np.r_[np.array([0.03, 0.10, 0.06]), reference_quaternion]
    gate = PlacementGate()
    assert gate.max_pos_m == pytest.approx(0.05)
    assert gate.max_shaft_deg == pytest.approx(60.0)

    sample = make_sample([0.05, 0.10, 0.06], reference_quaternion)
    result = gate.check(sample, reference_pose)
    assert result.passed
    assert result.position_error_m == pytest.approx(0.02, abs=1e-6)
    assert result.shaft_angle_deg == pytest.approx(0.0, abs=1e-6)
    assert result.message.startswith("Placement ok")

    moved = make_sample([0.09, 0.10, 0.06], reference_quaternion)
    result = gate.check(moved, reference_pose)
    assert not result.passed
    assert result.position_error_m > 0.05
    assert "move pen" in result.message
    assert "Placement rejected" in result.message

    turned = make_sample([0.03, 0.10, 0.06], xyzw_about_z(110.0))
    result = gate.check(turned, reference_pose)
    assert not result.passed
    assert result.shaft_angle_deg == pytest.approx(80.0, abs=1e-6)
    assert "turn pen" in result.message

    both = make_sample([0.09, 0.10, 0.06], xyzw_about_z(110.0))
    result = gate.check(both, reference_pose)
    assert not result.passed
    assert "move pen" in result.message and "turn pen" in result.message

    # A reversed +X branch is resolved before placement and then accepted.
    reference_axis = make_sample([0.0, 0.0, 0.0], reference_quaternion).axis
    reversed_sample = make_sample([0.03, 0.10, 0.06], xyzw_about_z(30.0 + 180.0))
    resolver = AxisSignResolver()
    resolved = resolver.resolve_sample(reversed_sample, reference_axis=reference_axis)
    result = gate.check(resolved, reference_pose)
    assert result.passed
    assert result.shaft_angle_deg == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError):
        gate.check(sample, np.zeros(6))
    with pytest.raises(ValueError):
        PlacementGate(max_pos_m=0.0)
    with pytest.raises(ValueError):
        PlacementGate(max_shaft_deg=0.0)


def test_placement_gate_accepts_inclusive_boundaries():
    gate = PlacementGate(max_pos_m=0.05, max_shaft_deg=60.0)
    identity_pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    at_position_boundary = make_sample([0.05, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    assert float(np.linalg.norm(at_position_boundary.position.astype(np.float64))) > 0.05
    result = gate.check(at_position_boundary, identity_pose)
    assert result.passed
    assert result.position_error_m == pytest.approx(0.05, abs=1e-9)

    at_angle_boundary = make_sample([0.0, 0.0, 0.0], xyzw_about_z(60.0 + 5e-10))
    result = gate.check(at_angle_boundary, identity_pose)
    assert result.passed
    assert result.shaft_angle_deg == pytest.approx(60.0, abs=1e-8)

    outside = make_sample([0.0, 0.0, 0.0], xyzw_about_z(60.001))
    result = gate.check(outside, identity_pose)
    assert not result.passed
    assert "turn pen" in result.message


def test_placement_gate_clip_002_frame0_boundary_through_adapter():
    from unitree_dex5s_pen_spin.deploy.reference import load_clip_reference

    reference = load_clip_reference("clip_002")
    reference_pose = reference.object_pose[0]
    position = reference_pose[:3].astype(np.float64) + np.array([0.0, 0.05, 0.0])
    socket = FakeSocket(
        [
            pose_message(
                10.0,
                position=position,
                quaternion_xyzw=reference_pose[3:],
            )
        ]
    )
    adapter = PoseAdapter("inproc://fp5d_test", "clip_002", socket=socket)
    sample = adapter.poll(now=10.0, mono=1.0)
    assert sample.position.dtype == np.float64
    resolver = AxisSignResolver()
    resolved = resolver.resolve_sample(
        sample, reference_axis=reference.pen_features[0, 3:6], stamp=sample.received
    )
    gate = PlacementGate(max_pos_m=0.05, max_shaft_deg=60.0)
    result = gate.check(resolved, reference_pose)
    assert result.passed, result.message
    assert result.position_error_m == pytest.approx(0.05, abs=1e-9)


def test_pose_adapter_non_latching_timeout_recovers_in_ready():
    socket = FakeSocket()
    adapter = PoseAdapter(
        "inproc://fp5d_test",
        None,
        max_age=0.14,
        startup_timeout_s=0.5,
        socket=socket,
    )

    with pytest.raises(PoseTimeout):
        adapter.poll(now=10.0, mono=0.0, latch_timeout=False)
    with pytest.raises(PoseTimeout):
        adapter.poll(now=10.6, mono=0.6, latch_timeout=False)
    assert adapter.fault is None

    socket.messages.append(pose_message(10.7, position=(0.01, 0.02, 0.03)))
    sample = adapter.poll(now=10.7, mono=0.7, latch_timeout=False)
    assert np.allclose(sample.position, [0.01, 0.02, 0.03])

    with pytest.raises(PoseTimeout):
        adapter.poll(now=11.0, mono=1.0, latch_timeout=False)
    assert adapter.fault is None

    socket.messages.append(pose_message(11.1, position=(0.04, 0.05, 0.06)))
    recovered = adapter.poll(now=11.1, mono=1.1, latch_timeout=False)
    assert np.allclose(recovered.position, [0.04, 0.05, 0.06])
    assert adapter.fault is None
