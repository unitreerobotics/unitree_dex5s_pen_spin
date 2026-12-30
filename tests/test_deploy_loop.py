# SPDX-License-Identifier: BSD-3-Clause
"""Hardware-free checks for the 50 Hz deployment state machine."""

import io
import json
import math
import os
import queue
import sys

import numpy as np
import pytest

from unitree_dex5s_pen_spin.deploy import loop as loop_module
from unitree_dex5s_pen_spin.deploy.action import ResidualActionFilter
from unitree_dex5s_pen_spin.deploy.config import (
    FINGER_ROLL1_JOINTS,
    OPEN_SPLAY_POSE_RAD,
    PROXIMAL_LARGE_JOINTS,
    DeploymentConfig,
)
from unitree_dex5s_pen_spin.deploy.hand import HandFault, HandState, HandTimeout, TargetGuard
from unitree_dex5s_pen_spin.deploy.loop import (
    DeploymentLoop,
    DeploymentState,
    PenDropFault,
    _TerminalKeyReader,
)
from unitree_dex5s_pen_spin.deploy.obs import (
    build_policy_observation,
    encode_pen_pose_6d,
)
from unitree_dex5s_pen_spin.deploy.pose import (
    AxisSignResolver,
    PoseFault,
    PoseSample,
    PoseTimeout,
)
from unitree_dex5s_pen_spin.deploy.reference import ClipReference
from unitree_dex5s_pen_spin.deploy.safety import (
    LoopOverrun,
    SafetyFault,
    TakeoverFault,
    smoothstep_ramp,
)
from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

JOINT_COUNT = 22
LIMITS = np.tile(np.array([-1.0, 1.0], dtype=np.float64), (JOINT_COUNT, 1))


def make_reference(frames=3):
    joint_pos = np.empty((frames, JOINT_COUNT), dtype=np.float32)
    for frame in range(frames):
        joint_pos[frame] = 0.02 + 0.001 * frame
    positions = np.array(
        [[0.02, 0.10 + 0.001 * frame, 0.05] for frame in range(frames)],
        dtype=np.float32,
    )
    quaternions = np.tile(
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (frames, 1)
    )
    object_pose = np.concatenate((positions, quaternions), axis=1)
    pen_features = np.stack(
        [encode_pen_pose_6d(pose) for pose in object_pose], axis=0
    ).astype(np.float32)
    link_pos = np.zeros((frames, 21, 3), dtype=np.float32)
    command = np.concatenate(
        (joint_pos, pen_features, link_pos.reshape(frames, -1)), axis=1
    ).astype(np.float32)
    return ClipReference(
        clip_id="clip_test",
        joint_pos=joint_pos,
        object_pose=object_pose,
        pen_features=pen_features,
        link_pos=link_pos,
        command=command,
    )


def reference_sample(reference, frame=0, position=None, quaternion=None):
    pose = reference.object_pose[frame]
    return PoseSample(
        position=np.asarray(
            pose[:3] if position is None else position, dtype=np.float32
        ),
        quaternion=np.asarray(
            pose[3:] if quaternion is None else quaternion, dtype=np.float64
        ),
        timestamp=10.0,
        received=1.0,
    )


class FakeTime:
    def __init__(self, start=1.0, wall_start=10.0, extra_sleep=None):
        self.now = float(start)
        self.start = float(start)
        self.wall_start = float(wall_start)
        self.extra_sleep = {} if extra_sleep is None else dict(extra_sleep)
        self.sleep_calls = 0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def wall(self):
        return self.wall_start + (self.now - self.start)

    def sleep(self, duration):
        self.sleep_calls += 1
        self.sleeps.append(float(duration))
        self.now += max(0.0, float(duration))
        extra = self.extra_sleep.get(self.sleep_calls, 0.0)
        if callable(extra):
            extra = extra()
        self.now += float(extra)


class FakeHand:
    def __init__(
        self,
        q=None,
        dq=None,
        *,
        temperature=36.0,
        track_command=True,
        fail_connect=None,
        fail_read=None,
        on_send=None,
        on_read=None,
    ):
        self.q = (
            np.zeros(JOINT_COUNT, dtype=np.float64)
            if q is None
            else np.asarray(q, dtype=np.float64).copy()
        )
        self.dq = (
            np.zeros(JOINT_COUNT, dtype=np.float64)
            if dq is None
            else np.asarray(dq, dtype=np.float64).copy()
        )
        self.temperature = float(temperature)
        self.track_command = bool(track_command)
        self.fail_connect = fail_connect
        self.fail_read = fail_read
        self.on_send = on_send
        self.on_read = on_read
        self.release_error = None
        self.connected = False
        self.closed = False
        self.seq = 0
        self.read_calls = 0
        self.read_q_history = []
        self.sent = []
        self.events = []
        self.release_calls = 0
        self.close_calls = 0

    def connect(self, startup_timeout=5.0):
        self.events.append("connect")
        if self.fail_connect is not None:
            raise self.fail_connect
        self.connected = True

    def read_fresh(self, last_seq=None, timeout=0.2):
        self.read_calls += 1
        self.events.append("read")
        if self.fail_read is not None:
            failure = (
                self.fail_read(self) if callable(self.fail_read) else self.fail_read
            )
            if failure is not None:
                raise failure
        self.seq += 1
        self.read_q_history.append(self.q.copy())
        temperatures = np.full((JOINT_COUNT, 2), self.temperature, dtype=np.float64)
        state = HandState(
            q=self.q.copy(),
            dq=self.dq.copy(),
            tau=np.zeros(JOINT_COUNT, dtype=np.float64),
            temperatures_wire=temperatures,
            max_temperature_c=self.temperature,
            seq=self.seq,
            stamp_mono=0.0,
        )
        if self.on_read is not None:
            self.on_read(self, self.read_calls)
        return state

    def send(self, target, kp=2.0, kd=0.1):
        self.events.append("send")
        array = np.asarray(target, dtype=np.float64)
        assert array.shape == (JOINT_COUNT,)
        index = len(self.sent)
        self.sent.append({"target": array.copy(), "kp": kp, "kd": kd})
        if self.track_command:
            self.q = array.copy()
        if self.on_send is not None:
            self.on_send(self, index)

    def release(self):
        self.events.append("release")
        self.release_calls += 1
        if self.release_error is not None:
            raise self.release_error

    def close(self):
        self.events.append("close")
        self.close_calls += 1
        self.closed = True


class FakePose:
    def __init__(self, sample, fail=None):
        self.sample = sample
        self.fail = fail
        self.connected = False
        self.closed = False
        self.poll_calls = 0

    def connect(self):
        self.connected = True

    def poll(self, now=None, mono=None, *, latch_timeout=True):
        self.poll_calls += 1
        if self.fail is not None:
            failure = self.fail(self) if callable(self.fail) else self.fail
            if failure is not None:
                raise failure
        return PoseSample(
            position=self.sample.position.copy(),
            quaternion=self.sample.quaternion.copy(),
            timestamp=10.0 if now is None else float(now),
            received=1.0 if mono is None else float(mono),
            mode=self.sample.mode,
            directed=self.sample.directed,
        )

    def close(self):
        self.closed = True


class FakePolicy:
    def __init__(self, actions=None, default=None, on_act=None):
        self.actions = [] if actions is None else [np.asarray(a) for a in actions]
        self.default = default
        self.on_act = on_act
        self.observations = []

    def act(self, obs):
        index = len(self.observations)
        self.observations.append(np.asarray(obs, dtype=np.float32).copy())
        if self.on_act is not None:
            self.on_act(self, index)
        if self.actions:
            return np.asarray(
                self.actions[min(index, len(self.actions) - 1)], dtype=np.float32
            )
        if self.default is not None:
            value = self.default(index) if callable(self.default) else self.default
            return np.asarray(value, dtype=np.float32)
        return np.zeros(JOINT_COUNT, dtype=np.float32)


class FakeSignalGuard:
    def __init__(self):
        self._count = 0
        self.last_signal = None
        self.armed = False

    def __enter__(self):
        self.armed = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.armed = False
        return False

    @property
    def count(self):
        return self._count

    @property
    def requested(self):
        return self._count > 0

    @property
    def immediate(self):
        return self._count >= 2

    def trigger(self, signum=2):
        self._count += 1
        self.last_signal = signum


def make_config(**overrides):
    values = {
        "move_ease_s": 0.1,
        "neutral_ease_s": 0.1,
        "hold_s": 1.0,
        "hold_ramp_s": 0.0,
        "hold_max_speed_rad_s": 8.0,
        "wait_for_confirmation": False,
    }
    values.update(overrides)
    return DeploymentConfig(**values)


def make_loop(
    reference=None,
    *,
    config=None,
    hand=None,
    pose=None,
    policy=None,
    signal_guard=None,
    time_source=None,
    wait_for_confirmation=None,
    input_fn=None,
    key_poller=None,
    output=None,
    axis_resolver=None,
    target_guard=None,
):
    reference = make_reference() if reference is None else reference
    config = make_config() if config is None else config
    if wait_for_confirmation is not None:
        config.wait_for_confirmation = bool(wait_for_confirmation)
    hand = FakeHand() if hand is None else hand
    pose = FakePose(reference_sample(reference)) if pose is None else pose
    policy = FakePolicy() if policy is None else policy
    output = io.StringIO() if output is None else output
    guard = FakeSignalGuard() if signal_guard is None else signal_guard
    fake_time = FakeTime() if time_source is None else time_source
    loop = DeploymentLoop(
        config,
        reference,
        LIMITS,
        policy,
        hand,
        pose,
        input_fn=(lambda prompt="": "") if input_fn is None else input_fn,
        key_poller=key_poller,
        output=output,
        monotonic=fake_time.monotonic,
        wall_time=fake_time.wall,
        sleep=fake_time.sleep,
        signal_guard=guard,
        axis_resolver=axis_resolver,
        target_guard=target_guard,
    )
    return loop, fake_time, output, guard


def _ramp_sample_count(start, end, duration_s):
    return len(list(smoothstep_ramp(start, end, duration_s, 50)))


def test_observation_order_hold_track_ema_persistence_and_raw_action():
    reference = make_reference(frames=3)
    q0 = np.linspace(-0.05, 0.05, JOINT_COUNT)
    dq0 = np.linspace(-0.4, 0.4, JOINT_COUNT)
    hand = FakeHand(q=q0, dq=dq0, track_command=False)
    raws = [np.full(JOINT_COUNT, -0.3 + 0.01 * i, dtype=np.float32) for i in range(60)]
    policy = FakePolicy(actions=raws)
    loop, _, output, _ = make_loop(reference, hand=hand, policy=policy)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.policy_ticks == 50 + 3 - 1
    assert len(policy.observations) == 52
    assert len(hand.sent) == 6 + 52
    assert hand.release_calls == 1
    assert hand.close_calls == 1

    sample_pose = reference_sample(reference).pose_xyzw
    expected_first = build_policy_observation(
        reference.command[0],
        q0,
        dq0,
        sample_pose,
        np.zeros(JOINT_COUNT, dtype=np.float32),
    )
    obs0 = policy.observations[0]
    assert obs0.shape == (163,)
    assert obs0.dtype == np.float32
    np.testing.assert_array_equal(obs0, expected_first)
    np.testing.assert_array_equal(obs0[:91], reference.command[0])
    np.testing.assert_array_equal(obs0[91:113], q0.astype(np.float32))
    np.testing.assert_array_equal(
        obs0[113:135], dq0.astype(np.float32) * np.float32(0.25)
    )
    np.testing.assert_array_equal(obs0[135:141], encode_pen_pose_6d(sample_pose))
    np.testing.assert_array_equal(obs0[141:163], np.zeros(JOINT_COUNT, dtype=np.float32))

    frames = []
    for observation in policy.observations:
        frame = next(
            index
            for index in range(3)
            if np.array_equal(observation[:91], reference.command[index])
        )
        frames.append(frame)
    assert frames[:50] == [0] * 50
    assert frames[50:] == [1, 2]

    for index in range(1, len(policy.observations)):
        np.testing.assert_array_equal(
            policy.observations[index][141:163], raws[index - 1]
        )

    filter_ = ResidualActionFilter()
    expected_targets = []
    for index, observation in enumerate(policy.observations):
        _, target = filter_.step(raws[index], reference.joint_pos[frames[index]])
        expected_targets.append(target)
    policy_sent = hand.sent[6 : 6 + len(policy.observations)]
    np.testing.assert_array_equal(
        np.stack([item["target"] for item in policy_sent]).astype(np.float32),
        np.stack(expected_targets),
    )

    status_lines = [line for line in output.getvalue().splitlines() if line.startswith("[status]")]
    assert len(status_lines) >= 2
    assert "state=HOLD" in status_lines[0]
    assert "state=TRACK" in status_lines[-1]
    for line in status_lines:
        for field in ("frame=", "pose_age=", "temp=", "raw_max=", "res_max=", "guard="):
            assert field in line


def test_start_ramp_smoothstep_from_measured_to_reference_frame_zero():
    reference = make_reference(frames=1)
    q0 = np.full(JOINT_COUNT, -0.03)
    hand = FakeHand(q=q0, track_command=False)
    config = make_config(move_ease_s=0.2)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    start = np.clip(q0, LIMITS[:, 0], LIMITS[:, 1])
    end = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    expected = list(smoothstep_ramp(start, end, 0.2, 50))
    assert len(expected) == 11
    sent = [item["target"] for item in hand.sent[: len(expected)]]
    np.testing.assert_allclose(sent, expected, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(sent[0], start, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(sent[-1], end, atol=0.0, rtol=0.0)
    assert all(item["kp"] == 2.0 and item["kd"] == 0.10 for item in hand.sent)


def test_start_ramp_opens_and_splays_before_closing_to_frame_zero():
    reference = make_reference(frames=1)
    curled = np.full(JOINT_COUNT, -0.5, dtype=np.float64)
    hand = FakeHand(q=curled, track_command=True)
    config = make_config(move_ease_s=1.0)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    ramp_ticks = int(round(config.move_ease_s * 50)) + 1
    ramp = np.stack([item["target"] for item in hand.sent[:ramp_ticks]])
    start = np.clip(curled, LIMITS[:, 0], LIMITS[:, 1])
    open_pose = np.clip(
        np.asarray(OPEN_SPLAY_POSE_RAD, dtype=np.float64),
        LIMITS[:, 0],
        LIMITS[:, 1],
    )
    end = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    expected_open = np.zeros(JOINT_COUNT, dtype=np.float64)
    expected_open[DEX5S_JOINT_ORDER.index("right_index_finger_yaw_joint")] = 0.25
    expected_open[DEX5S_JOINT_ORDER.index("right_middle_finger_yaw_joint")] = 0.08
    expected_open[DEX5S_JOINT_ORDER.index("right_ring_finger_yaw_joint")] = -0.08
    expected_open[DEX5S_JOINT_ORDER.index("right_little_finger_yaw_joint")] = -0.25
    np.testing.assert_array_equal(open_pose, expected_open)

    matches = np.flatnonzero(np.all(ramp == open_pose, axis=1))
    assert len(matches) == 1
    open_index = int(matches[0])
    assert 0 < open_index < ramp_ticks - 1
    np.testing.assert_allclose(ramp[0], start, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(ramp[-1], end, atol=0.0, rtol=0.0)
    steps = np.diff(ramp, axis=0)
    assert np.all(np.max(np.abs(steps), axis=1) > 0.0)
    assert float(np.max(np.abs(steps))) <= config.max_target_speed_rad_s * 0.02 + 1e-12


@pytest.mark.parametrize("start_kind", ["zeros", "near_open"])
def test_start_ramp_near_open_pose_skips_splay_stage(start_kind):
    reference = make_reference(frames=1)
    open_pose = np.clip(
        np.asarray(OPEN_SPLAY_POSE_RAD, dtype=np.float64),
        LIMITS[:, 0],
        LIMITS[:, 1],
    )
    if start_kind == "zeros":
        q0 = np.zeros(JOINT_COUNT, dtype=np.float64)
    else:
        q0 = np.clip(open_pose + 0.10, LIMITS[:, 0], LIMITS[:, 1])
    hand = FakeHand(q=q0, track_command=False)
    config = make_config(move_ease_s=0.2)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    end = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    expected = list(smoothstep_ramp(q0, end, 0.2, 50))
    assert len(expected) == 11
    sent = np.stack([item["target"] for item in hand.sent[: len(expected)]])
    np.testing.assert_allclose(sent, expected, atol=0.0, rtol=0.0)


def test_staged_splay_ramp_rejects_too_short_move_seconds():
    reference = make_reference(frames=1)
    curled = np.full(JOINT_COUNT, -0.5, dtype=np.float64)
    hand = FakeHand(q=curled, track_command=False)
    config = make_config(move_ease_s=0.1)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    with pytest.raises(ValueError, match="--move-seconds.*max_target_speed_rad_s"):
        loop.run()

    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1


def test_first_signal_runs_smoothstep_neutral_ramp_then_releases():
    reference = make_reference(frames=5)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True)
    guard = FakeSignalGuard()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len + 3:
            captured["last_q"] = hand.read_q_history[-1].copy()
            guard.trigger(2)

    captured = {}
    hand = FakeHand(on_send=on_send)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert "SIGINT" in result.reason
    assert result.policy_ticks == 4
    last_q = np.clip(captured["last_q"], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    expected_neutral = list(smoothstep_ramp(last_q, neutral, 0.2, 50))
    assert len(expected_neutral) == 11
    offsets = [item["target"] for item in hand.sent[ramp_len + 4 :]]
    np.testing.assert_allclose(offsets, expected_neutral, atol=0.0, rtol=0.0)
    assert len(hand.sent) == ramp_len + 4 + len(expected_neutral)
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.closed
    assert hand.events[-2:] == ["release", "close"]
    assert "immediate release" not in output.getvalue()


def test_second_signal_releases_immediately_without_neutral_ramp():
    reference = make_reference(frames=5)
    config = make_config(return_to_neutral=True)
    guard = FakeSignalGuard()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len + 3:
            guard.trigger(2)
            guard.trigger(15)

    hand = FakeHand(on_send=on_send)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert result.policy_ticks == 4
    assert len(hand.sent) == ramp_len + 4
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]


@pytest.mark.parametrize("mode", ["timeout", "overtemperature"])
def test_hand_fault_and_overtemperature_release_immediately(mode):
    reference = make_reference(frames=5)
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    if mode == "timeout":

        def on_send(hand, index):
            if index == ramp_len + 3:
                hand.fail_read = HandFault("Dex5s state sequence stalled")

    else:

        def on_send(hand, index):
            if index == ramp_len + 3:
                hand.temperature = 121.0

    hand = FakeHand(on_send=on_send)
    loop, _, _, _ = make_loop(reference, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandFault)
    assert result.policy_ticks == 4
    assert len(hand.sent) == ramp_len + 4
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    if mode == "overtemperature":
        assert "temperature" in str(result.fault)


def test_hand_connect_fault_closes_without_commands_or_release():
    reference = make_reference()
    hand = FakeHand(fail_connect=HandTimeout("No Dex5s state received"))
    loop, _, _, _ = make_loop(reference, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandTimeout)
    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1


@pytest.mark.parametrize(("commanded", "expected_releases"), [(False, 0), (True, 1)])
def test_first_send_fault_releases_only_if_write_was_attempted(
    commanded, expected_releases
):
    reference = make_reference(frames=1)

    class FaultingHand(FakeHand):
        def __init__(self):
            super().__init__(track_command=False)
            self.commanded = False

        def send(self, target, kp=2.0, kd=0.1):
            self.events.append("send")
            self.commanded = commanded
            raise HandFault("Dex5s DDS command write failed")

    hand = FaultingHand()
    loop, _, _, _ = make_loop(reference, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandFault)
    assert hand.sent == []
    assert hand.release_calls == expected_releases
    assert hand.close_calls == 1


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (PoseTimeout("No fresh FP5D pose within 0.14 s"), PoseTimeout),
        (PoseFault("Expected palm_link and wxyz"), PoseFault),
    ],
)
def test_pose_timeout_and_protocol_fault_abort_with_neutral_ramp(error, kind):
    reference = make_reference(frames=5)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    fail_poll = 3
    captured = {}
    hand = FakeHand()

    def fail(pose):
        if pose.poll_calls >= fail_poll:
            captured["last_q"] = hand.read_q_history[-1].copy()
            return error
        return None

    pose = FakePose(reference_sample(reference), fail=fail)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, pose=pose
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, kind)
    assert result.policy_ticks == 2
    assert len(hand.sent) == ramp_len + 2 + 11
    last_q = np.clip(captured["last_q"], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    expected_neutral = list(smoothstep_ramp(last_q, neutral, 0.2, 50))
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[ramp_len + 2 :]],
        expected_neutral,
        atol=0.0,
        rtol=0.0,
    )
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


def test_placement_rejection_holds_frame_zero_until_ready_timeout():
    reference = make_reference()
    config = make_config(
        neutral_ease_s=0.2,
        startup_timeout_s=0.06,
        return_to_neutral=True,
    )
    q0 = np.full(JOINT_COUNT, 0.05)
    bad_position = reference.object_pose[0][:3] + np.array([0.2, 0.0, 0.0])
    pose = FakePose(
        reference_sample(reference, position=bad_position), fail=None
    )
    hand = FakeHand(q=q0, track_command=False)
    policy = FakePolicy()
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, pose=pose, policy=policy
    )

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    frame0 = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    neutral_len = _ramp_sample_count(np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]), neutral, 0.2)
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, SafetyFault)
    assert "Placement rejected" in str(result.fault)
    assert policy.observations == []
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len + 3 + neutral_len
    for item in hand.sent[ramp_len : ramp_len + 3]:
        np.testing.assert_allclose(item["target"], frame0, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[ramp_len + 3 :]],
        list(smoothstep_ramp(np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]), neutral, 0.2, 50)),
        atol=0.0,
        rtol=0.0,
    )
    assert "Placement rejected" in output.getvalue()
    assert "ready: pen dist=" in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


def test_loop_overrun_latches_fault_and_runs_neutral_ramp():
    reference = make_reference()
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.1, return_to_neutral=True
    )
    time_source = FakeTime(extra_sleep={1: 0.15})
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, time_source=time_source
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, LoopOverrun)
    assert result.policy_ticks == 0
    assert len(hand.sent) == 1 + 6
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_stale_pose_during_target_guard_is_caught_before_send():
    reference = make_reference(frames=1)
    config = make_config(
        move_ease_s=0.1,
        neutral_ease_s=0.1,
        pose_max_age_s=0.05,
        return_to_neutral=True,
    )
    time_source = FakeTime()
    neutral_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )

    class DelayingGuard(TargetGuard):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def apply(
            self,
            target,
            *,
            dt=None,
            max_speed_rad_s=None,
            measured=None,
            max_tracking_lead_rad=None,
        ):
            self.calls += 1
            if self.calls == 8:
                time_source.now += 0.08
            return super().apply(
                target,
                dt=dt,
                max_speed_rad_s=max_speed_rad_s,
                measured=measured,
                max_tracking_lead_rad=max_tracking_lead_rad,
            )

    guard = DelayingGuard(
        LIMITS[:, 0],
        LIMITS[:, 1],
        max_speed_rad_s=config.max_target_speed_rad_s,
        dt=0.02,
        takeover_tolerance_rad=config.takeover_tolerance_rad,
    )
    hand = FakeHand(track_command=False)
    pose = FakePose(reference_sample(reference))
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        time_source=time_source,
        target_guard=guard,
    )

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, PoseTimeout)
    assert result.policy_ticks == 1
    assert len(hand.sent) == ramp_len + 1 + neutral_len
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[ramp_len + 1 :]],
        np.zeros((neutral_len, JOINT_COUNT)),
        atol=0.0,
        rtol=0.0,
    )
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_delayed_penultimate_neutral_tick_finishes_at_exact_neutral():
    reference = make_reference(frames=5)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    signal_guard = FakeSignalGuard()
    time_source = FakeTime()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    captured = {}

    def on_send(hand, index):
        if index == ramp_len + 3:
            captured["last_q"] = hand.read_q_history[-1].copy()
            signal_guard.trigger(2)
        if index == ramp_len + 4 + 9:
            captured["delayed"] = True
            time_source.now += 0.01995

    hand = FakeHand(track_command=True, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        signal_guard=signal_guard,
        time_source=time_source,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert result.policy_ticks == 4
    assert captured["delayed"]
    start = np.clip(captured["last_q"], LIMITS[:, 0], LIMITS[:, 1])
    expected_neutral = list(smoothstep_ramp(start, neutral, 0.2, 50))
    assert len(expected_neutral) == 11
    assert len(hand.sent) == ramp_len + 4 + len(expected_neutral) + 1
    np.testing.assert_allclose(hand.sent[-1]["target"], neutral, atol=1e-12, rtol=0.0)
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_pose_axis_sign_is_resolved_into_observation():
    reference = make_reference(frames=1)
    flipped_quaternion = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    pose = FakePose(
        reference_sample(reference, quaternion=flipped_quaternion)
    )
    hand = FakeHand(track_command=False)
    policy = FakePolicy()
    loop, _, _, _ = make_loop(
        reference, hand=hand, pose=pose, policy=policy
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert len(policy.observations) == 50
    np.testing.assert_array_equal(
        policy.observations[0][135:141], reference.pen_features[0]
    )


@pytest.mark.parametrize("token", ["", "c", "C", "go", "start"])
def test_wait_for_confirmation_holds_frame_zero_until_start_token(token):
    reference = make_reference(frames=3)
    prompts = []

    def input_fn(prompt=""):
        prompts.append(prompt)
        return token

    loop, _, output, _ = make_loop(
        reference, wait_for_confirmation=True, input_fn=input_fn
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.policy_ticks == 50 + 3 - 1
    assert prompts == [""]
    text = output.getvalue()
    assert "Press Enter" in text
    assert "state RAMP_TO_START -> READY" in text
    assert "state READY -> HOLD" in text
    assert "state HOLD -> TRACK" in text
    assert "state TRACK -> DONE" in text
    assert "RETURN_NEUTRAL" not in text


def test_release_and_close_run_in_finally_after_unexpected_error():
    reference = make_reference(frames=3)

    def on_act(policy, index):
        if index == 2:
            raise ValueError("actor produced a bad value")

    policy = FakePolicy(on_act=on_act)
    hand = FakeHand()
    pose = FakePose(reference_sample(reference))
    loop, _, _, _ = make_loop(
        reference, hand=hand, pose=pose, policy=policy
    )

    with pytest.raises(ValueError, match="actor produced"):
        loop.run()

    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert pose.closed


def test_close_runs_in_finally_even_when_release_raises():
    reference = make_reference(frames=1)
    hand = FakeHand()
    hand.release_error = HandFault("Dex5s DDS release write failed")
    pose = FakePose(reference_sample(reference))
    loop, _, _, _ = make_loop(reference, hand=hand, pose=pose)

    with pytest.raises(HandFault, match="release write failed"):
        loop.run()

    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


def test_preflight_takeover_failure_sends_nothing_and_skips_release():
    reference = make_reference()
    hand = FakeHand(q=np.zeros(JOINT_COUNT))
    hand.q[0] = 5.0
    loop, _, output, _ = make_loop(reference, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, TakeoverFault)
    assert result.policy_ticks == 0
    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1
    assert "fault:" in output.getvalue()


def test_preflight_overtemperature_sends_nothing_and_skips_release():
    reference = make_reference()
    hand = FakeHand(temperature=121.0)
    loop, _, output, _ = make_loop(reference, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandFault)
    assert "temperature" in str(result.fault)
    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1
    assert "fault:" in output.getvalue()


def test_ready_pose_timeout_aborts_after_timeout_with_neutral_ramp():
    reference = make_reference(frames=1)
    config = make_config(startup_timeout_s=0.04, return_to_neutral=True)
    pose = FakePose(
        reference_sample(reference),
        fail=PoseTimeout("No fresh FP5D pose within 0.14 s"),
    )
    hand = FakeHand(track_command=False)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, pose=pose
    )

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    neutral_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, PoseTimeout)
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len + 2 + neutral_len
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[ramp_len : ramp_len + 2]],
        np.stack(
            [
                np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
                for _ in range(2)
            ]
        ),
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[ramp_len + 2 :]],
        np.zeros((neutral_len, JOINT_COUNT)),
        atol=0.0,
        rtol=0.0,
    )
    assert "ready: waiting for FP5D pen pose..." in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


def test_ready_protocol_pose_fault_aborts_with_neutral_ramp():
    reference = make_reference(frames=1)
    config = make_config(return_to_neutral=True)
    pose = FakePose(
        reference_sample(reference),
        fail=PoseFault("Expected palm_link and wxyz"),
    )
    hand = FakeHand(track_command=False)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, pose=pose
    )

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    neutral_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, PoseFault)
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len + neutral_len
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed
    assert "fault: PoseFault" in output.getvalue()


def test_signal_during_init_sends_nothing_and_skips_release():
    reference = make_reference()
    guard = FakeSignalGuard()

    def on_read(hand, calls):
        guard.trigger(2)

    hand = FakeHand(on_read=on_read)
    loop, _, _, _ = make_loop(
        reference,
        hand=hand,
        signal_guard=guard,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert "SIGINT" in result.reason
    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1


def test_keyboard_interrupt_during_init_closes_without_release():
    reference = make_reference()

    def on_read(hand, calls):
        raise KeyboardInterrupt

    hand = FakeHand(on_read=on_read)
    pose = FakePose(reference_sample(reference))
    loop, _, _, guard = make_loop(reference, hand=hand, pose=pose)

    with pytest.raises(KeyboardInterrupt):
        loop.run()

    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1
    assert pose.closed
    assert guard.armed is False


class SpyAxisResolver:
    def __init__(self):
        self.inner = AxisSignResolver()
        self.resets = 0
        self.resolved = []

    def reset(self):
        self.resets += 1
        self.inner.reset()

    def resolve_sample(self, sample, reference_axis=None, stamp=None):
        self.resolved.append(
            (sample.position.copy(), np.asarray(reference_axis, dtype=np.float64).copy())
        )
        return self.inner.resolve_sample(
            sample, reference_axis=reference_axis, stamp=stamp
        )


def test_ready_axis_resolver_uses_fresh_pose_on_confirmation():
    reference = make_reference(frames=1)
    initial_position = reference.object_pose[0][:3].copy()
    fresh_position = (initial_position + np.array([0.01, 0.0, 0.0])).astype(
        np.float32
    )
    pose = FakePose(reference_sample(reference, position=initial_position))
    hand = FakeHand(track_command=False)
    policy = FakePolicy()
    time_source = FakeTime()
    spy = SpyAxisResolver()
    confirmations = queue.Queue()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len:
            pose.sample = reference_sample(reference, position=fresh_position)
            confirmations.put("")

    hand.on_send = on_send
    loop, _, _, _ = make_loop(
        reference,
        hand=hand,
        pose=pose,
        policy=policy,
        time_source=time_source,
        wait_for_confirmation=True,
        input_fn=lambda prompt="": confirmations.get(),
        axis_resolver=spy,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert spy.resets >= 2
    np.testing.assert_allclose(spy.resolved[0][0], initial_position, atol=0.0)
    np.testing.assert_allclose(spy.resolved[1][0], fresh_position, atol=0.0)
    fresh_sample = reference_sample(reference, position=fresh_position)
    np.testing.assert_allclose(
        policy.observations[0][135:141],
        encode_pen_pose_6d(fresh_sample.pose_xyzw),
        atol=1e-6,
        rtol=0.0,
    )


def test_ramp_to_frame_zero_without_pen_ready_hold_retry_and_start():
    reference = make_reference(frames=3)
    q0 = np.full(JOINT_COUNT, -0.03)
    config = make_config(wait_for_confirmation=True)
    confirmations = queue.Queue()
    pose = FakePose(reference_sample(reference))
    pose.fail = lambda p: PoseTimeout("Waiting for a fresh FP5D pose")
    bad_position = reference.object_pose[0][:3] + np.array([0.054, 0.0, 0.0])
    good_position = reference.object_pose[0][:3] + np.array([0.030, 0.0, 0.0])
    state_dir = {"aligned": False}

    class NotifyingOutput(io.StringIO):
        def write(self, text):
            written = super().write(text)
            if "Placement rejected:" in text and not state_dir["aligned"]:
                state_dir["aligned"] = True
                pose.sample = reference_sample(reference, position=good_position)
                confirmations.put("")
            return written

    output = NotifyingOutput()
    time_source = FakeTime()
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    records = []
    box = {}

    def on_send(hand, index):
        loop = box["loop"]
        records.append(
            {
                "state": loop.state,
                "time": time_source.now,
                "target": hand.sent[index]["target"].copy(),
                "reads": hand.read_calls,
                "polls": pose.poll_calls,
            }
        )
        if index == ramp_len + 2:
            pose.fail = None
            pose.sample = reference_sample(reference, position=bad_position)
            confirmations.put("")

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    policy = FakePolicy()
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        time_source=time_source,
        input_fn=lambda prompt="": confirmations.get(),
        output=output,
    )
    box["loop"] = loop

    result = loop.run()

    frame0 = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    ramp = [record for record in records if record["state"] is DeploymentState.RAMP_TO_START]
    ready = [record for record in records if record["state"] is DeploymentState.READY]
    hold = [record for record in records if record["state"] is DeploymentState.HOLD]
    track = [record for record in records if record["state"] is DeploymentState.TRACK]
    expected_ramp = list(
        smoothstep_ramp(
            np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]), frame0, 0.1, 50
        )
    )
    assert len(ramp) == len(expected_ramp) == ramp_len
    np.testing.assert_allclose(
        [record["target"] for record in ramp],
        expected_ramp,
        atol=0.0,
        rtol=0.0,
    )
    assert all(record["polls"] == 0 for record in ramp)
    assert len(ready) >= 4
    for record in ready:
        np.testing.assert_allclose(record["target"], frame0, atol=0.0, rtol=0.0)
    ready_times = [record["time"] for record in ready]
    np.testing.assert_allclose(
        np.diff(ready_times), np.full(len(ready) - 1, 0.02), atol=1e-12, rtol=0.0
    )
    ready_reads = [record["reads"] for record in ready]
    assert np.all(np.diff(ready_reads) == 1)
    assert hold
    assert track
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "clip complete"
    assert result.policy_ticks == 50 + 3 - 1
    assert len(policy.observations) == 52
    frames = [
        next(
            index
            for index in range(3)
            if np.array_equal(observation[:91], reference.command[index])
        )
        for observation in policy.observations
    ]
    assert frames[:50] == [0] * 50
    assert frames[50:] == [1, 2]
    fresh_sample = reference_sample(reference, position=good_position)
    np.testing.assert_allclose(
        policy.observations[0][135:141],
        encode_pen_pose_6d(fresh_sample.pose_xyzw),
        atol=1e-6,
        rtol=0.0,
    )
    text = output.getvalue()
    assert "Placement rejected" in text
    assert "54 mm" in text
    assert "Adjust pen and press Enter/'c' again" in text
    assert "Placement ok" in text
    assert "state RAMP_TO_START -> READY" in text
    assert "state READY -> HOLD" in text
    assert "state HOLD -> TRACK" in text
    assert "state TRACK -> DONE" in text
    assert "RETURN_NEUTRAL" not in text
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


@pytest.mark.parametrize("token", ["q", "quit", "exit", " Q "])
def test_ready_cancel_returns_to_neutral_and_releases(token):
    reference = make_reference(frames=1)
    q0 = np.full(JOINT_COUNT, 0.04)
    confirmations = queue.Queue()
    pose = FakePose(reference_sample(reference))
    pose.fail = lambda p: PoseTimeout("Waiting for a fresh FP5D pose")
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len + 2:
            confirmations.put(token)

    hand = FakeHand(q=q0, track_command=True, on_send=on_send)
    policy = FakePolicy()
    config = make_config(return_to_neutral=True)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        wait_for_confirmation=True,
        input_fn=lambda prompt="": confirmations.get(),
    )

    result = loop.run()

    frame0 = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1])
    neutral_len = _ramp_sample_count(frame0, neutral, 0.1)
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert "operator cancel" in result.reason
    assert result.policy_ticks == 0
    assert policy.observations == []
    assert len(hand.sent) >= ramp_len + 3 + neutral_len
    for item in hand.sent[ramp_len : -neutral_len]:
        np.testing.assert_allclose(item["target"], frame0, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[-neutral_len:]],
        list(smoothstep_ramp(frame0, neutral, 0.1, 50)),
        atol=0.0,
        rtol=0.0,
    )
    text = output.getvalue()
    assert "stop: operator cancel" in text
    assert "state READY -> RETURN_NEUTRAL" in text
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert pose.closed


def test_ready_eof_cancels_like_q():
    reference = make_reference(frames=1)
    q0 = np.zeros(JOINT_COUNT)
    pose = FakePose(reference_sample(reference))
    pose.fail = lambda p: PoseTimeout("Waiting for a fresh FP5D pose")
    hand = FakeHand(q=q0, track_command=False)
    policy = FakePolicy()
    config = make_config(return_to_neutral=True)

    def input_fn(prompt=""):
        raise EOFError

    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        wait_for_confirmation=True,
        input_fn=input_fn,
    )

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    frame0 = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1])
    neutral_len = _ramp_sample_count(q0, neutral, 0.1)
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert "operator cancel" in result.reason
    assert result.policy_ticks == 0
    assert len(hand.sent) >= ramp_len + neutral_len
    for item in hand.sent[ramp_len:-neutral_len]:
        np.testing.assert_allclose(item["target"], frame0, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[-neutral_len:]],
        list(smoothstep_ramp(q0, neutral, 0.1, 50)),
        atol=0.0,
        rtol=0.0,
    )
    assert "stop: operator cancel" in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


def test_second_signal_during_policy_inference_releases_without_sending():
    reference = make_reference(frames=5)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    guard = FakeSignalGuard()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_act(policy, index):
        if index == 2:
            guard.trigger(2)
            guard.trigger(15)

    policy = FakePolicy(on_act=on_act)
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, policy=policy, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert "SIGTERM" in result.reason
    assert result.policy_ticks == 2
    assert len(hand.sent) == ramp_len + 2
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_second_signal_during_feedback_read_releases_without_sending():
    reference = make_reference(frames=5)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    guard = FakeSignalGuard()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_read(hand, calls):
        if len(hand.sent) == ramp_len + 1 and guard.count == 0:
            guard.trigger(2)
            guard.trigger(15)

    hand = FakeHand(track_command=False, on_read=on_read)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert "SIGTERM" in result.reason
    assert result.policy_ticks == 1
    assert len(hand.sent) == ramp_len + 1
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_second_signal_during_neutral_ramp_feedback_stops_immediately():
    reference = make_reference(frames=5)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    guard = FakeSignalGuard()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    state = {"first_signal": False, "post_signal_reads": 0}

    def on_send(hand, index):
        if index == ramp_len + 3:
            guard.trigger(2)
            state["first_signal"] = True

    def on_read(hand, calls):
        if state["first_signal"]:
            state["post_signal_reads"] += 1
            if state["post_signal_reads"] == 1:
                guard.trigger(15)

    hand = FakeHand(track_command=False, on_send=on_send, on_read=on_read)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert result.policy_ticks == 4
    assert len(hand.sent) == ramp_len + 4
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert "immediate release requested during neutral ramp" in output.getvalue()


def test_signal_guard_stays_active_through_release_and_close():
    reference = make_reference(frames=1)
    guard = FakeSignalGuard()
    observed = []

    class GuardObservingHand(FakeHand):
        def release(self):
            observed.append(("release", guard.armed))
            super().release()

        def close(self):
            observed.append(("close", guard.armed))
            super().close()

    hand = GuardObservingHand(track_command=False)
    loop, _, _, _ = make_loop(
        reference, hand=hand, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert observed == [("release", True), ("close", True)]
    assert guard.armed is False


def test_tick_zero_stall_aborts_before_first_ramp_command():
    reference = make_reference(frames=1)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.1)
    time_source = FakeTime()

    class SlowGuard(TargetGuard):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def apply(
            self,
            target,
            *,
            dt=None,
            max_speed_rad_s=None,
            measured=None,
            max_tracking_lead_rad=None,
        ):
            self.calls += 1
            if self.calls == 1:
                time_source.now += 0.15
            return super().apply(
                target,
                dt=dt,
                max_speed_rad_s=max_speed_rad_s,
                measured=measured,
                max_tracking_lead_rad=max_tracking_lead_rad,
            )

    guard = SlowGuard(
        LIMITS[:, 0],
        LIMITS[:, 1],
        max_speed_rad_s=config.max_target_speed_rad_s,
        dt=0.02,
        takeover_tolerance_rad=config.takeover_tolerance_rad,
    )
    hand = FakeHand(track_command=False)
    pose = FakePose(reference_sample(reference))
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        time_source=time_source,
        target_guard=guard,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, LoopOverrun)
    assert result.policy_ticks == 0
    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1
    assert pose.closed


def test_policy_overrun_aborts_before_stale_command():
    reference = make_reference(frames=1)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.1, return_to_neutral=True
    )
    time_source = FakeTime()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    neutral_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )

    def on_act(policy, index):
        if index == 0:
            time_source.now += 0.15

    hand = FakeHand(track_command=False)
    policy = FakePolicy(on_act=on_act)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        policy=policy,
        time_source=time_source,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, LoopOverrun)
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len + neutral_len
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_stale_pose_during_inference_aborts_before_sending():
    reference = make_reference(frames=1)
    config = make_config(
        move_ease_s=0.1,
        neutral_ease_s=0.1,
        pose_max_age_s=0.05,
        return_to_neutral=True,
    )
    time_source = FakeTime()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    neutral_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )

    def on_act(policy, index):
        if index == 0:
            time_source.now += 0.08

    hand = FakeHand(track_command=False)
    policy = FakePolicy(on_act=on_act)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        policy=policy,
        time_source=time_source,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, PoseTimeout)
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len + neutral_len
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_neutral_ramp_overrun_aborts_before_sending():
    reference = make_reference(frames=3)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    time_source = FakeTime()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    guard = FakeSignalGuard()
    state = {"first_signal": False}

    def on_act(policy, index):
        if index == 2:
            guard.trigger(2)
            state["first_signal"] = True

    def on_read(hand, calls):
        if state["first_signal"] and len(hand.sent) == ramp_len + 2:
            time_source.now += 0.15

    hand = FakeHand(track_command=False, on_read=on_read)
    policy = FakePolicy(on_act=on_act)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        policy=policy,
        signal_guard=guard,
        time_source=time_source,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, LoopOverrun)
    assert result.policy_ticks == 2
    assert len(hand.sent) == ramp_len + 2
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert "shutdown fault: LoopOverrun" in output.getvalue()


def test_stall_between_dt_and_overrun_rebases_deadline_without_extra_sleep():
    reference = make_reference(frames=2)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.1)
    time_source = FakeTime(extra_sleep={1: 0.09})
    send_times = []

    def on_send(hand, index):
        send_times.append(time_source.now)

    hand = FakeHand(track_command=False, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, time_source=time_source
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert send_times[0] == pytest.approx(1.0)
    assert send_times[1] == pytest.approx(1.11)
    assert send_times[2] == pytest.approx(1.11)
    assert send_times[3] - send_times[2] == pytest.approx(0.02)


def test_ramp_tick_zero_uses_preflight_state_and_hold_tick_reuses_ready_pose():
    reference = make_reference(frames=1)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.1)
    time_source = FakeTime()
    captured = {}

    def on_send(hand, index):
        if index == 0:
            captured["reads"] = hand.read_calls
            captured["polls"] = pose.poll_calls

    def on_act(policy, index):
        if index == 0:
            captured["hold_reads"] = hand.read_calls
            captured["hold_polls"] = pose.poll_calls

    hand = FakeHand(track_command=False, on_send=on_send)
    pose = FakePose(reference_sample(reference))
    policy = FakePolicy(on_act=on_act)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        time_source=time_source,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert captured["reads"] == 1
    assert captured["polls"] == 0
    assert captured["hold_reads"] == 7
    assert captured["hold_polls"] == 1


def test_ramp_does_not_require_pose_and_ready_holds_frame_zero():
    reference = make_reference(frames=1)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.2, return_to_neutral=True
    )
    confirmations = queue.Queue()
    pose = FakePose(reference_sample(reference))
    pose.fail = lambda p: PoseTimeout("Waiting for a fresh FP5D pose")
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    captured = {}

    def on_send(hand, index):
        if index == ramp_len - 1:
            captured["ramp_polls"] = pose.poll_calls
        if index == ramp_len + 1:
            confirmations.put("q")

    hand = FakeHand(track_command=False, on_send=on_send)
    policy = FakePolicy()
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        wait_for_confirmation=True,
        input_fn=lambda prompt="": confirmations.get(),
    )

    result = loop.run()

    frame0 = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    assert captured["ramp_polls"] == 0
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.policy_ticks == 0
    assert policy.observations == []
    for item in hand.sent[ramp_len : ramp_len + 2]:
        np.testing.assert_allclose(item["target"], frame0, atol=0.0, rtol=0.0)
    assert "ready: waiting for FP5D pen pose..." in output.getvalue()
    assert "fault:" not in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_blocked_write_250ms_triggers_loop_overrun():
    reference = make_reference(frames=1)
    config = make_config(
        move_ease_s=0.1, neutral_ease_s=0.1, return_to_neutral=True
    )
    time_source = FakeTime()

    def on_send(hand, index):
        if index == 0:
            time_source.now += 0.25

    hand = FakeHand(track_command=False, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, time_source=time_source
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, LoopOverrun)
    assert result.policy_ticks == 0
    neutral_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )
    assert len(hand.sent) == 1 + neutral_len
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_exact_dt_slippage_rebases_deadline_without_extra_sleep():
    reference = make_reference(frames=2)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.1)
    time_source = FakeTime(extra_sleep={1: 0.02})
    send_times = []

    def on_send(hand, index):
        send_times.append(time_source.now)

    hand = FakeHand(track_command=False, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, time_source=time_source
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert send_times[0] == pytest.approx(1.0)
    assert send_times[1] == pytest.approx(1.04)
    assert send_times[2] == pytest.approx(1.04)
    assert send_times[3] - send_times[2] == pytest.approx(0.02)


def test_loop_passes_actual_elapsed_interval_to_target_guard():
    reference = make_reference(frames=1)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.1)

    class SpyGuard(TargetGuard):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.dts = []
            self.speeds = []

        def apply(
            self,
            target,
            *,
            dt=None,
            max_speed_rad_s=None,
            measured=None,
            max_tracking_lead_rad=None,
        ):
            self.dts.append(dt)
            self.speeds.append(max_speed_rad_s)
            return super().apply(
                target,
                dt=dt,
                max_speed_rad_s=max_speed_rad_s,
                measured=measured,
                max_tracking_lead_rad=max_tracking_lead_rad,
            )

    guard = SpyGuard(
        LIMITS[:, 0],
        LIMITS[:, 1],
        max_speed_rad_s=config.max_target_speed_rad_s,
        dt=0.02,
        takeover_tolerance_rad=config.takeover_tolerance_rad,
    )
    loop, _, _, _ = make_loop(
        reference, config=config, target_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert guard.dts[0] is None
    assert all(
        dt == pytest.approx(0.02, abs=1e-9) for dt in guard.dts[1:]
    )


@pytest.mark.parametrize("move_ease_s", [0.1, 0.0])
def test_short_move_seconds_rejected_before_arming(move_ease_s):
    reference = make_reference(frames=1)
    reference.joint_pos[0] = 0.0
    reference.joint_pos[0, 0] = 1.0
    config = make_config(
        move_ease_s=move_ease_s,
        neutral_ease_s=0.1,
        max_target_speed_rad_s=8.0,
    )
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    with pytest.raises(ValueError, match="--move-seconds.*max_target_speed_rad_s"):
        loop.run()

    assert hand.sent == []
    assert hand.release_calls == 0
    assert hand.close_calls == 1


def test_neutral_ramp_extends_duration_for_speed_limit():
    reference = make_reference(frames=5)
    config = make_config(
        move_ease_s=0.1,
        neutral_ease_s=0.1,
        max_target_speed_rad_s=8.0,
        return_to_neutral=True,
    )
    q0 = np.zeros(JOINT_COUNT)
    q0[0] = 0.9
    reference.joint_pos[0] = q0.astype(np.float32)
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    guard_signal = FakeSignalGuard()
    captured = {}

    def on_send(hand, index):
        if index == ramp_len + 2:
            captured["last_q"] = hand.read_q_history[-1].copy()
            guard_signal.trigger(2)

    guard = TargetGuard(
        LIMITS[:, 0],
        LIMITS[:, 1],
        max_speed_rad_s=config.max_target_speed_rad_s,
        dt=0.02,
        takeover_tolerance_rad=config.takeover_tolerance_rad,
    )
    hand = FakeHand(q=q0, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        signal_guard=guard_signal,
        target_guard=guard,
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert result.policy_ticks == 3
    start = np.clip(captured["last_q"], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    max_delta = float(np.max(np.abs(neutral - start)))
    effective_ease_s = max(
        config.neutral_ease_s,
        math.ceil(1.5 * max_delta / (config.max_target_speed_rad_s * 0.02)) * 0.02,
    )
    assert effective_ease_s > config.neutral_ease_s
    expected_neutral = list(
        smoothstep_ramp(start, neutral, effective_ease_s, 50)
    )
    assert len(hand.sent) == ramp_len + 3 + len(expected_neutral)
    np.testing.assert_allclose(
        [item["target"] for item in hand.sent[ramp_len + 3 :]],
        expected_neutral,
        atol=1e-12,
        rtol=0.0,
    )


def test_preflight_polls_until_first_pose_arrives():
    reference = make_reference(frames=1)

    def fail_first_two(pose):
        if pose.poll_calls <= 2:
            return PoseTimeout("Waiting for a fresh FP5D pose")
        return None

    pose = FakePose(reference_sample(reference), fail=fail_first_two)
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, hand=hand, pose=pose)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert pose.poll_calls >= 3


class FakeZmqModule:
    PUB = 1
    SNDHWM = 2
    LINGER = 3
    NOBLOCK = 4

    class Again(Exception):
        pass

    def __init__(self, *, send_again=False):
        self.send_again = send_again
        self.socket_options = []
        module = self

        class Context:
            @staticmethod
            def instance():
                return module

        self.Context = Context

    def socket(self, kind):
        socket = FakeZmqSocket(self, kind)
        self.socket_options.append(socket)
        return socket


class FakeZmqSocket:
    def __init__(self, module, kind):
        self.module = module
        self.kind = kind
        self.options = {}
        self.bound = None
        self.sent = []
        self.closed = False
        self.close_linger = None

    def setsockopt(self, option, value):
        self.options[option] = value

    def bind(self, endpoint):
        self.bound = endpoint

    def send_string(self, data, flags=0):
        assert flags == self.module.NOBLOCK
        if self.module.send_again:
            raise self.module.Again()
        self.sent.append(data)

    def close(self, linger=0):
        self.closed = True
        self.close_linger = linger


def test_frame_endpoint_publishes_phase_and_frame_telemetry(monkeypatch):
    fake_zmq = FakeZmqModule()
    monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
    reference = make_reference(frames=3)
    config = make_config(frame_endpoint="tcp://127.0.0.1:5566")
    confirmations = queue.Queue()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len + 2:
            confirmations.put("")

    hand = FakeHand(track_command=False, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        wait_for_confirmation=True,
        input_fn=lambda prompt="": confirmations.get(),
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert len(fake_zmq.socket_options) == 1
    socket = fake_zmq.socket_options[0]
    assert socket.kind == fake_zmq.PUB
    assert socket.bound == "tcp://127.0.0.1:5566"
    assert socket.options[fake_zmq.SNDHWM] == 2
    assert socket.options[fake_zmq.LINGER] == 0
    assert socket.closed
    assert socket.close_linger == 0

    packets = [json.loads(text) for text in socket.sent]
    assert packets
    for packet in packets:
        assert set(packet) == {"clip", "phase", "frame", "timestamp", "q"}
        assert packet["clip"] == reference.clip_id
        assert isinstance(packet["frame"], int)
        assert isinstance(packet["timestamp"], float)
        assert len(packet["q"]) == JOINT_COUNT
        assert all(math.isfinite(value) for value in packet["q"])
        np.testing.assert_allclose(packet["q"], np.zeros(JOINT_COUNT), atol=0.0)
    phases = [packet["phase"] for packet in packets]
    transitions = [phases[0]]
    for phase in phases[1:]:
        if phase != transitions[-1]:
            transitions.append(phase)
    assert transitions == [
        "RAMP_TO_START",
        "READY",
        "HOLD",
        "TRACK",
        "DONE",
    ]
    by_phase = {
        phase: [packet for packet in packets if packet["phase"] == phase]
        for phase in transitions
    }
    assert len(by_phase["RAMP_TO_START"]) == ramp_len
    assert len(by_phase["READY"]) >= 3
    assert len(by_phase["HOLD"]) == 50
    assert [packet["frame"] for packet in by_phase["HOLD"]] == [0] * 50
    assert [packet["frame"] for packet in by_phase["TRACK"]] == [1, 2]
    assert all(
        packet["frame"] == 0 for packet in by_phase["READY"]
    )
    assert len(by_phase["DONE"]) == 1
    assert by_phase["DONE"][0]["frame"] == 2


def test_frame_endpoint_publishes_measured_joint_angles(monkeypatch):
    fake_zmq = FakeZmqModule()
    monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
    reference = make_reference(frames=1)
    q0 = np.linspace(-0.04, 0.05, JOINT_COUNT)
    config = make_config(frame_endpoint="inproc://frame_q_test")
    hand = FakeHand(q=q0, track_command=False)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    socket = fake_zmq.socket_options[0]
    packets = [json.loads(text) for text in socket.sent]
    assert packets
    for packet in packets:
        q = np.asarray(packet["q"], dtype=np.float64)
        assert q.shape == (JOINT_COUNT,)
        assert np.isfinite(q).all()
        np.testing.assert_allclose(q, q0, atol=0.0, rtol=0.0)


def test_frame_endpoint_return_neutral_publishes_ramp_then_done(monkeypatch):
    fake_zmq = FakeZmqModule()
    monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
    reference = make_reference(frames=3)
    config = make_config(
        frame_endpoint="inproc://frame_neutral_test", return_to_neutral=True
    )
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    socket = fake_zmq.socket_options[0]
    phases = [json.loads(text)["phase"] for text in socket.sent]
    transitions = [phases[0]]
    for phase in phases[1:]:
        if phase != transitions[-1]:
            transitions.append(phase)
    assert transitions == [
        "RAMP_TO_START",
        "HOLD",
        "TRACK",
        "RETURN_NEUTRAL",
        "DONE",
    ]
    assert phases[-1] == "DONE"


def test_frame_endpoint_publishes_estop_on_default_fault(monkeypatch):
    fake_zmq = FakeZmqModule()
    monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
    reference = make_reference(frames=1)
    config = make_config(
        frame_endpoint="inproc://frame_estop_test", startup_timeout_s=0.04
    )
    pose = FakePose(
        reference_sample(reference),
        fail=PoseFault("Expected palm_link and wxyz"),
    )
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand, pose=pose)

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    socket = fake_zmq.socket_options[0]
    packets = [json.loads(text) for text in socket.sent]
    assert packets
    assert packets[-1]["phase"] == "ESTOP"
    assert all(packet["phase"] != "RETURN_NEUTRAL" for packet in packets)


def test_frame_endpoint_send_again_is_nonblocking_and_closes(monkeypatch):
    fake_zmq = FakeZmqModule(send_again=True)
    monkeypatch.setitem(sys.modules, "zmq", fake_zmq)
    reference = make_reference(frames=1)
    config = make_config(frame_endpoint="inproc://frame_test")
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert len(fake_zmq.socket_options) == 1
    socket = fake_zmq.socket_options[0]
    assert socket.bound == "inproc://frame_test"
    assert socket.sent == []
    assert socket.closed
    assert socket.close_linger == 0


def test_key_poller_starts_from_ready_and_retries_rejected_placement():
    reference = make_reference(frames=3)
    config = make_config(wait_for_confirmation=True)
    q0 = np.full(JOINT_COUNT, -0.03)
    bad_position = reference.object_pose[0][:3] + np.array([0.054, 0.0, 0.0])
    good_position = reference.object_pose[0][:3] + np.array([0.030, 0.0, 0.0])
    pose = FakePose(reference_sample(reference, position=bad_position))
    policy = FakePolicy()
    keys = queue.Queue()
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    ready_sends = {"count": 0}

    def on_send(hand, index):
        if index == ramp_len - 1:
            keys.put("c")
        elif index >= ramp_len:
            ready_sends["count"] += 1
            if ready_sends["count"] == 1:
                pose.sample = reference_sample(reference, position=good_position)
                keys.put("c")

    def key_poller():
        try:
            return keys.get_nowait()
        except queue.Empty:
            return None

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        key_poller=key_poller,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.policy_ticks == 50 + 3 - 1
    text = output.getvalue()
    assert (
        "ready: holding clip frame 0; place and align the pen, then "
        "press 'c' or Enter to start, 'b' to stop" in text
    )
    assert "Placement rejected" in text
    assert "Adjust pen and press 'c' or Enter again, or 'b' to stop" in text
    assert "Placement ok" in text
    assert "state READY -> HOLD" in text
    assert "state HOLD -> TRACK" in text
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert pose.closed


@pytest.mark.parametrize("phase", ["RAMP_TO_START", "READY", "HOLD", "TRACK"])
def test_key_poller_stop_key_returns_to_neutral_and_releases(phase):
    reference = make_reference(frames=5)
    wait_for_confirmation = phase in ("RAMP_TO_START", "READY")
    config = make_config(
        move_ease_s=0.1,
        neutral_ease_s=0.1,
        wait_for_confirmation=wait_for_confirmation,
        return_to_neutral=True,
    )
    q0 = np.full(JOINT_COUNT, 0.03)
    pose = FakePose(reference_sample(reference))
    stop = {"value": False}
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    if phase == "RAMP_TO_START":
        calls = {"count": 0}

        def key_poller():
            calls["count"] += 1
            return "b" if calls["count"] == 2 else None

    else:

        def key_poller():
            return "b" if stop["value"] else None

    box = {}

    def on_act(policy, index):
        if phase == "HOLD" and index == 0:
            stop["value"] = True
        elif phase == "TRACK" and box["loop"].state is DeploymentState.TRACK:
            stop["value"] = True

    def on_send(hand, index):
        if phase == "READY" and index == ramp_len - 1:
            stop["value"] = True

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    policy = FakePolicy(on_act=on_act)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        key_poller=key_poller,
    )
    box["loop"] = loop

    result = loop.run()

    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator stop ('b')"
    assert "stop: operator stop ('b')" in output.getvalue()
    assert "state RETURN_NEUTRAL -> DONE" in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert pose.closed
    np.testing.assert_allclose(
        hand.sent[-1]["target"], neutral, atol=1e-12, rtol=0.0
    )
    if phase in ("RAMP_TO_START", "READY"):
        assert result.policy_ticks == 0
        assert policy.observations == []
    elif phase == "HOLD":
        assert result.policy_ticks == 1
    else:
        assert result.policy_ticks == 51


@pytest.mark.parametrize("phase", ["RAMP_TO_START", "READY", "HOLD", "TRACK"])
def test_key_poller_stop_key_releases_in_place_by_default(phase):
    reference = make_reference(frames=5)
    wait_for_confirmation = phase in ("RAMP_TO_START", "READY")
    config = make_config(
        move_ease_s=0.1,
        neutral_ease_s=0.1,
        wait_for_confirmation=wait_for_confirmation,
    )
    assert config.return_to_neutral is False
    q0 = np.full(JOINT_COUNT, 0.03)
    pose = FakePose(reference_sample(reference))
    stop = {"value": False}
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    if phase == "RAMP_TO_START":
        calls = {"count": 0}

        def key_poller():
            calls["count"] += 1
            return "b" if calls["count"] == 2 else None

    else:

        def key_poller():
            return "b" if stop["value"] else None

    box = {}

    def on_act(policy, index):
        if phase == "HOLD" and index == 0:
            stop["value"] = True
        elif phase == "TRACK" and box["loop"].state is DeploymentState.TRACK:
            stop["value"] = True

    def on_send(hand, index):
        if phase == "READY" and index == ramp_len - 1:
            stop["value"] = True

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    policy = FakePolicy(on_act=on_act)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
        key_poller=key_poller,
    )
    box["loop"] = loop

    result = loop.run()

    neutral = np.clip(config.neutral_pose_rad, LIMITS[:, 0], LIMITS[:, 1])
    expected_sends = {
        "RAMP_TO_START": 1,
        "READY": ramp_len,
        "HOLD": ramp_len + 1,
        "TRACK": ramp_len + 51,
    }
    expected_ticks = {"RAMP_TO_START": 0, "READY": 0, "HOLD": 1, "TRACK": 51}
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator stop ('b')"
    assert result.policy_ticks == expected_ticks[phase]
    assert len(hand.sent) == expected_sends[phase]
    assert not np.allclose(hand.sent[-1]["target"], neutral)
    text = output.getvalue()
    assert "stop: operator stop ('b')" in text
    assert "RETURN_NEUTRAL" not in text
    assert "state RAMP_TO_START -> DONE" in text or "state READY -> DONE" in text or (
        "state HOLD -> DONE" in text or "state TRACK -> DONE" in text
    )
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert pose.closed


@pytest.mark.parametrize("token", ["q", EOFError])
def test_line_mode_cancel_releases_in_place_by_default(token):
    reference = make_reference(frames=1)
    q0 = np.full(JOINT_COUNT, 0.04)
    pose = FakePose(reference_sample(reference))
    pose.fail = lambda p: PoseTimeout("Waiting for a fresh FP5D pose")
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    confirmations = queue.Queue()

    def on_send(hand, index):
        if index == ramp_len + 2:
            confirmations.put("token")

    if token == EOFError:

        def input_fn(prompt=""):
            while True:
                item = confirmations.get()
                if item == "token":
                    raise EOFError

    else:

        def input_fn(prompt=""):
            while True:
                item = confirmations.get()
                if item == "token":
                    return token

    hand = FakeHand(q=q0, track_command=True, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        hand=hand,
        pose=pose,
        wait_for_confirmation=True,
        input_fn=input_fn,
    )

    result = loop.run()

    frame0 = np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1])
    neutral = np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1])
    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator cancel"
    assert result.policy_ticks == 0
    assert len(hand.sent) >= ramp_len + 3
    for item in hand.sent[ramp_len:]:
        np.testing.assert_allclose(item["target"], frame0, atol=0.0, rtol=0.0)
    assert not np.allclose(hand.sent[-1]["target"], neutral)
    text = output.getvalue()
    assert "stop: operator cancel" in text
    assert "RETURN_NEUTRAL" not in text
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert pose.closed


def test_default_signal_releases_in_place_without_neutral_ramp():
    reference = make_reference(frames=5)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.2)
    assert config.return_to_neutral is False
    guard = FakeSignalGuard()
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len + 3:
            guard.trigger(2)

    hand = FakeHand(on_send=on_send)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, signal_guard=guard
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert result.fault is None
    assert "SIGINT" in result.reason
    assert result.policy_ticks == 4
    assert len(hand.sent) == ramp_len + 4
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert "RETURN_NEUTRAL" not in output.getvalue()
    assert "immediate release" not in output.getvalue()


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (PoseTimeout("No fresh FP5D pose within 0.14 s"), PoseTimeout),
        (PoseFault("Expected palm_link and wxyz"), PoseFault),
    ],
)
def test_default_safety_fault_releases_immediately_without_neutral_ramp(error, kind):
    reference = make_reference(frames=5)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.2)
    assert config.return_to_neutral is False
    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    hand = FakeHand()

    def fail(pose):
        if pose.poll_calls >= 3:
            return error
        return None

    pose = FakePose(reference_sample(reference), fail=fail)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand, pose=pose
    )

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, kind)
    assert result.policy_ticks == 2
    assert len(hand.sent) == ramp_len + 2
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert hand.events[-2:] == ["release", "close"]
    assert pose.closed
    assert "RETURN_NEUTRAL" not in output.getvalue()


def test_resolved_large_gains_are_sent_as_vectors():
    reference = make_reference(frames=1)
    config = make_config(large_kp=3.5, large_kd=0.2)
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert hand.sent
    for item in hand.sent:
        assert isinstance(item["kp"], np.ndarray)
        assert isinstance(item["kd"], np.ndarray)
        assert item["kp"].shape == item["kd"].shape == (JOINT_COUNT,)
        assert item["kp"].dtype == item["kd"].dtype == np.float64
        for index, name in enumerate(DEX5S_JOINT_ORDER):
            if name in PROXIMAL_LARGE_JOINTS:
                assert item["kp"][index] == 3.5
                assert item["kd"][index] == 0.2
            else:
                assert item["kp"][index] == 2.0
                assert item["kd"][index] == 0.10


def test_resolved_gains_default_to_scalars_for_single_joint_override():
    reference = make_reference(frames=1)
    config = make_config(large_kp=3.0)
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    for item in hand.sent:
        assert item["kp"].shape == (JOINT_COUNT,)
        assert item["kd"].shape == (JOINT_COUNT,)
        index = DEX5S_JOINT_ORDER.index("right_thumb_pitch_joint")
        assert item["kp"][index] == 3.0
        assert item["kd"][index] == 0.10
        assert item["kp"][DEX5S_JOINT_ORDER.index("right_index_finger_yaw_joint")] == 2.0


def test_resolved_roll1_gains_override_finger_roll1_only():
    reference = make_reference(frames=1)
    config = make_config(
        large_kp=3.0, large_kd=0.2, roll1_kp=2.5, roll1_kd=0.085
    )
    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert hand.sent
    for item in hand.sent:
        assert isinstance(item["kp"], np.ndarray)
        assert isinstance(item["kd"], np.ndarray)
        assert item["kp"].shape == item["kd"].shape == (JOINT_COUNT,)
        for index, name in enumerate(DEX5S_JOINT_ORDER):
            if name in FINGER_ROLL1_JOINTS:
                assert item["kp"][index] == 2.5
                assert item["kd"][index] == 0.085
            elif name in PROXIMAL_LARGE_JOINTS:
                assert item["kp"][index] == 3.0
                assert item["kd"][index] == 0.2
            else:
                assert item["kp"][index] == 2.0
                assert item["kd"][index] == 0.10


def test_startup_progress_lines_report_each_stage_with_elapsed_ms():
    reference = make_reference(frames=1)
    loop, _, output, _ = make_loop(reference)

    assert loop.run().state is DeploymentState.DONE

    lines = output.getvalue().splitlines()
    for fragment in (
        "connecting DDS",
        "hand ready",
        "connecting pose stream",
        "starting ramp to frame 0",
        "ramp to frame 0 complete",
    ):
        matches = [
            line
            for line in lines
            if line.startswith("startup: +") and " ms " in line and fragment in line
        ]
        assert len(matches) == 1, (fragment, lines)


def test_start_ramp_discards_start_key_before_ready():
    reference = make_reference(frames=1)
    q0 = np.full(JOINT_COUNT, -0.03)
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    calls = {"count": 0}
    ready_sends = {"count": 0}
    box = {}

    def key_poller():
        calls["count"] += 1
        if calls["count"] == 1:
            return "c"
        if (
            calls["count"] > ramp_len + 20
            and box["loop"].state is DeploymentState.READY
        ):
            return "c"
        return None

    def on_send(hand, index):
        if box["loop"].state is DeploymentState.READY:
            ready_sends["count"] += 1

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=make_config(wait_for_confirmation=True),
        hand=hand,
        key_poller=key_poller,
    )
    box["loop"] = loop

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.reason == "clip complete"
    assert result.policy_ticks > 0
    assert ready_sends["count"] >= 20
    assert "operator stop" not in output.getvalue()


@pytest.mark.parametrize("token", ["c", "\r", "\n"])
def test_single_key_ready_starts_on_c_or_enter(token):
    reference = make_reference(frames=1)
    q0 = np.zeros(JOINT_COUNT, dtype=np.float64)
    ramp_len = _ramp_sample_count(
        q0,
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    keys = queue.Queue()

    def on_send(hand, index):
        if index == ramp_len - 1:
            keys.put(token)

    def key_poller():
        try:
            return keys.get_nowait()
        except queue.Empty:
            return None

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, _, _ = make_loop(
        reference,
        config=make_config(wait_for_confirmation=True),
        hand=hand,
        key_poller=key_poller,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.reason == "clip complete"
    assert result.policy_ticks > 0


class _FakeTermios:
    TCSADRAIN = 9

    class error(Exception):
        pass

    def __init__(self, saved=("saved",)):
        self.saved = list(saved)
        self.get_fds = []
        self.set_calls = []
        self.fail_set = None

    def tcgetattr(self, fd):
        self.get_fds.append(fd)
        return list(self.saved)

    def tcsetattr(self, fd, when, attrs):
        self.set_calls.append((fd, when, list(attrs)))
        if self.fail_set is not None:
            raise self.fail_set


class _FakeTty:
    def __init__(self):
        self.cbreak_fds = []

    def setcbreak(self, fd):
        self.cbreak_fds.append(fd)


class _FakeKeySelect:
    def __init__(self):
        self.readable = False

    def select(self, read_fds, write_fds, error_fds, timeout):
        assert timeout == 0.0
        if self.readable:
            return list(read_fds), [], []
        return [], [], []


class _FakeKeyOs:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read(self, fd, size):
        assert size == 64
        return self.chunks.pop(0) if self.chunks else b""


class _FakeTtyStream:
    def __init__(self, fd=7, tty=True):
        self.fd = fd
        self.tty = tty

    def isatty(self):
        return self.tty

    def fileno(self):
        return self.fd


def _install_fake_terminal(
    monkeypatch, chunks, *, tty=True, fd=7, fail_set=None, monotonic=None
):
    fake_termios = _FakeTermios()
    fake_termios.fail_set = fail_set
    fake_tty = _FakeTty()
    fake_select = _FakeKeySelect()
    fake_os = _FakeKeyOs(chunks)
    monkeypatch.setattr(loop_module, "termios", fake_termios)
    monkeypatch.setattr(loop_module, "tty", fake_tty)
    monkeypatch.setattr(loop_module, "select", fake_select)
    monkeypatch.setattr(loop_module, "os", fake_os)
    reader = _TerminalKeyReader(
        stream=_FakeTtyStream(fd=fd, tty=tty),
        monotonic=(lambda: 0.0) if monotonic is None else monotonic,
    )
    return reader, fake_termios, fake_tty, fake_select, fake_os


def test_terminal_key_reader_sets_cbreak_ignores_escapes_and_buffers_keys(
    monkeypatch,
):
    chunks = [
        b"\x1b[Abc\x1b[A",
        b"\x1b[C",
        b"\x1b",
        b"[D",
        b"C",
        b"\n",
        b"\r",
        b"q",
        b"x",
    ]
    reader, fake_termios, fake_tty, fake_select, _ = _install_fake_terminal(
        monkeypatch, chunks
    )

    assert reader.poll() is None
    with reader:
        assert fake_termios.get_fds == [7]
        assert fake_tty.cbreak_fds == [7]
        assert fake_termios.set_calls == []
        assert reader.poll() is None
        fake_select.readable = True
        assert reader.poll() == "b"
        assert reader.poll() == "c"
        assert reader.poll() is None
        assert reader.poll() is None
        assert reader.poll() is None
        assert reader.poll() is None
        assert reader.poll() == "c"
        assert reader.poll() == "c"
        assert reader.poll() == "c"
        assert reader.poll() == "b"
        assert reader.poll() is None
        assert reader.poll() is None
    assert fake_termios.set_calls == [(7, 9, ["saved"])]


def test_terminal_key_reader_drain_start_keys_keeps_escape_and_stop_keys(
    monkeypatch,
):
    reader, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [b"\x1b["]
    )
    with reader:
        fake_select.readable = True
        assert reader.poll() is None
        fake_os.chunks.extend([b"Cc"])
        reader.drain_start_keys()
        fake_select.readable = False
        assert reader.poll() is None
        fake_os.chunks.append(b"C")
        fake_select.readable = True
        assert reader.poll() == "c"


def test_terminal_key_reader_drain_start_keys_preserves_stop_keys(monkeypatch):
    reader, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [b"c\r\nb"]
    )
    with reader:
        fake_select.readable = True
        reader.drain_start_keys()
        fake_select.readable = False
        assert reader.poll() == "b"
        assert reader.poll() is None


def test_terminal_key_reader_drain_start_keys_preserves_partial_escape(
    monkeypatch,
):
    reader, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [b"\x1b"]
    )
    with reader:
        fake_select.readable = True
        assert reader.poll() is None
        reader.drain_start_keys()
        fake_os.chunks.append(b"[C")
        fake_select.readable = True
        assert reader.poll() is None
        assert reader.poll() is None


@pytest.mark.parametrize("key", [b"b", b"q"])
def test_terminal_key_reader_lone_esc_timeout_does_not_swallow_stop_keys(
    monkeypatch, key
):
    clock = {"now": 0.0}
    reader, _, _, fake_select, _ = _install_fake_terminal(
        monkeypatch, [b"\x1b", key], monotonic=lambda: clock["now"]
    )
    with reader:
        fake_select.readable = True
        assert reader.poll() is None
        clock["now"] = 0.56
        assert reader.poll() == "b"


def test_terminal_key_reader_expired_esc_still_accepts_csi_sequence(monkeypatch):
    clock = {"now": 0.0}
    reader, _, _, fake_select, _ = _install_fake_terminal(
        monkeypatch, [b"\x1b", b"[C"], monotonic=lambda: clock["now"]
    )
    with reader:
        fake_select.readable = True
        assert reader.poll() is None
        clock["now"] = 0.56
        assert reader.poll() is None


def test_terminal_key_reader_restores_termios_on_exception(monkeypatch):
    reader, fake_termios, fake_tty, fake_select, _ = _install_fake_terminal(
        monkeypatch, [b"\x03"]
    )

    with pytest.raises(KeyboardInterrupt):
        with reader:
            fake_select.readable = True
            reader.poll()

    assert fake_tty.cbreak_fds == [7]
    assert fake_termios.set_calls == [(7, 9, ["saved"])]


def test_terminal_key_reader_swallows_restore_error_and_skips_non_tty(monkeypatch):
    reader, fake_termios, _, _, _ = _install_fake_terminal(
        monkeypatch, [], fail_set=_FakeTermios.error("fd closed")
    )
    with reader:
        pass
    assert fake_termios.set_calls == [(7, 9, ["saved"])]

    reader, fake_termios, fake_tty, _, _ = _install_fake_terminal(
        monkeypatch, [], tty=False
    )
    with reader:
        assert not reader.active
    assert fake_termios.get_fds == []
    assert fake_termios.set_calls == []
    assert fake_tty.cbreak_fds == []


def test_finish_tick_exact_50hz_deadline_pacing():
    loop, time_source, _, _ = make_loop()
    loop._deadline = 1.0
    time_source.now = 1.01
    loop._finish_tick()
    assert loop._deadline == pytest.approx(1.02)
    assert len(time_source.sleeps) == 1
    assert time_source.sleeps[0] == pytest.approx(0.01)

    time_source.sleeps.clear()
    loop._deadline = 2.0
    time_source.now = 2.03
    loop._finish_tick()
    assert loop._deadline == pytest.approx(2.03)
    assert time_source.sleeps == []

    loop._finish_tick()
    assert loop._deadline == pytest.approx(2.05)
    assert len(time_source.sleeps) == 1
    assert time_source.sleeps[0] == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hold_s", 0.0),
        ("hold_s", -1.0),
        ("hold_s", float("nan")),
        ("hold_ramp_s", -0.01),
        ("hold_ramp_s", float("inf")),
        ("hold_max_speed_rad_s", 0.0),
        ("hold_max_speed_rad_s", float("nan")),
        ("max_tracking_lead_rad", -0.1),
        ("max_tracking_lead_rad", float("inf")),
    ],
)
def test_loop_rejects_invalid_hold_and_lead_config(field, value):
    config = make_config(**{field: value})
    with pytest.raises(ValueError, match=field):
        make_loop(config=config)


@pytest.mark.parametrize("value", [0.0, -1.0, 120.1, float("nan"), float("inf")])
def test_config_rejects_invalid_temperature_limit(value):
    with pytest.raises(ValueError, match="temperature_limit_c"):
        DeploymentConfig(temperature_limit_c=value)


@pytest.mark.parametrize("value", [0.0, -1.0, 120.1, float("nan"), float("inf")])
def test_loop_rejects_invalid_temperature_limit(value):
    config = make_config()
    config.temperature_limit_c = value
    with pytest.raises(ValueError, match="temperature_limit_c"):
        make_loop(config=config)


def test_hold_smoothstep_ramp_scales_raw_action():
    reference = make_reference(frames=2)
    reference.joint_pos[:] = 0.0
    hand = FakeHand(q=np.zeros(JOINT_COUNT), track_command=False)
    config = make_config(
        hold_s=0.2,
        hold_ramp_s=0.1,
        hold_max_speed_rad_s=8.0,
        max_tracking_lead_rad=0.0,
    )
    raw = np.full(JOINT_COUNT, 0.1, dtype=np.float32)
    policy = FakePolicy(default=raw)
    loop, _, _, _ = make_loop(reference, config=config, hand=hand, policy=policy)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    hold_ticks = 10
    ramp_ticks = 5
    total_ticks = hold_ticks + 2 - 1
    ramp_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )
    policy_sent = hand.sent[ramp_len:]
    assert len(policy_sent) == total_ticks

    expected_filter = ResidualActionFilter()
    expected_targets = []
    for tick in range(total_ticks):
        effective = raw
        if tick < hold_ticks and tick < ramp_ticks:
            frac = float(tick + 1) / float(ramp_ticks)
            gain = frac * frac * (3.0 - 2.0 * frac)
            effective = (raw * np.float32(gain)).astype(np.float32)
        frame = 0 if tick < hold_ticks else tick - hold_ticks + 1
        _, target = expected_filter.step(effective, reference.joint_pos[frame])
        expected_targets.append(target)
    np.testing.assert_allclose(
        np.stack([item["target"] for item in policy_sent]),
        np.stack(expected_targets),
        atol=1e-7,
        rtol=0.0,
    )
    assert policy_sent[0]["target"][0] < policy_sent[ramp_ticks]["target"][0]


def test_hold_speed_cap_and_track_full_speed():
    reference = make_reference(frames=2)
    reference.joint_pos[:] = 0.0
    reference.joint_pos[1] = 1.0
    hand = FakeHand(q=np.zeros(JOINT_COUNT))
    config = make_config(
        hold_s=0.2,
        hold_ramp_s=0.0,
        hold_max_speed_rad_s=1.5,
        max_target_speed_rad_s=8.0,
        max_tracking_lead_rad=0.0,
    )
    policy = FakePolicy(default=np.ones(JOINT_COUNT, dtype=np.float32))
    loop, _, _, _ = make_loop(reference, config=config, hand=hand, policy=policy)

    result = loop.run()

    assert result.state is DeploymentState.DONE
    hold_ticks = 10
    ramp_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )
    policy_sent = hand.sent[ramp_len:]
    assert len(policy_sent) == hold_ticks + 2 - 1
    targets = np.stack([item["target"] for item in policy_sent])
    previous = np.zeros(JOINT_COUNT)
    for tick in range(hold_ticks):
        step = np.max(np.abs(targets[tick] - previous))
        assert step <= 1.5 * 0.02 + 1e-9
        previous = targets[tick]
    track_step = np.max(np.abs(targets[hold_ticks] - targets[hold_ticks - 1]))
    assert track_step == pytest.approx(8.0 * 0.02)


def test_roll1_tracking_lead_clamp_and_disable():
    reference = make_reference(frames=1)
    reference.joint_pos[:] = 0.0
    roll1_indices = [
        DEX5S_JOINT_ORDER.index(name) for name in FINGER_ROLL1_JOINTS
    ]
    other_indices = [
        index for index in range(JOINT_COUNT) if index not in roll1_indices
    ]
    raw = np.ones(JOINT_COUNT, dtype=np.float32)
    ramp_len = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )

    clamped_hand = FakeHand(q=np.zeros(JOINT_COUNT), track_command=False)
    clamped_loop, _, _, _ = make_loop(
        reference,
        config=make_config(hold_s=1.0, max_tracking_lead_rad=0.40),
        hand=clamped_hand,
        policy=FakePolicy(default=raw),
    )
    assert clamped_loop.run().state is DeploymentState.DONE
    clamped_last = clamped_hand.sent[ramp_len + 50 - 1]["target"]
    np.testing.assert_allclose(clamped_last[roll1_indices], 0.40, atol=1e-7)
    np.testing.assert_allclose(clamped_last[other_indices], 0.50, atol=1e-7)

    disabled_hand = FakeHand(q=np.zeros(JOINT_COUNT), track_command=False)
    disabled_loop, _, _, _ = make_loop(
        reference,
        config=make_config(hold_s=1.0, max_tracking_lead_rad=0.0),
        hand=disabled_hand,
        policy=FakePolicy(default=raw),
    )
    assert disabled_loop.run().state is DeploymentState.DONE
    disabled_last = disabled_hand.sent[ramp_len + 50 - 1]["target"]
    np.testing.assert_allclose(disabled_last, 0.50, atol=1e-7)


def test_optional_telemetry_npz_arrays_and_save_after_release(tmp_path):
    reference = make_reference(frames=2)
    raw = np.linspace(-0.2, 0.2, JOINT_COUNT, dtype=np.float32)
    hand = FakeHand()
    log_path = tmp_path / "run.npz"
    config = make_config(log_path=log_path, wait_for_confirmation=True)
    probe = {}
    original_release = hand.release

    def release():
        probe["exists_at_release"] = log_path.exists()
        original_release()

    hand.release = release
    ramp_ticks = _ramp_sample_count(
        np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT), 0.1
    )
    start = {"value": False}

    def on_send(hand, index):
        if index == ramp_ticks + 1:
            start["value"] = True

    hand.on_send = on_send
    pose = FakePose(reference_sample(reference))
    pose.sample = PoseSample(
        position=pose.sample.position.copy(),
        quaternion=pose.sample.quaternion.copy(),
        timestamp=pose.sample.timestamp,
        received=pose.sample.received,
        mode="cylinder",
        directed=True,
    )
    pose.fail = (
        lambda p: PoseTimeout("Waiting for a fresh FP5D pose")
        if p.poll_calls == 1
        else None
    )

    def key_poller():
        return "c" if start["value"] else None

    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=FakePolicy(default=raw),
        key_poller=key_poller,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert probe["exists_at_release"] is False
    assert log_path.exists()
    policy_ticks = 50 + 2 - 1
    ready_ticks = 2
    ticks = ramp_ticks + ready_ticks + policy_ticks
    assert len(hand.sent) == ticks
    with np.load(log_path) as data:
        assert set(data.files) == {
            "t_mono",
            "state",
            "frame",
            "q",
            "dq",
            "tau",
            "target",
            "raw_action",
            "pen_pose",
            "pose_age_s",
            "max_temp_c",
            "state_seq",
            "raw_pen_pose",
            "pose_mode",
            "pose_directed",
            "temperatures_max_per_motor",
            "clip_id",
            "stop_reason",
            "joint_names",
            "kp_vec",
            "kd_vec",
            "ref_joint_pos_0",
        }
        assert data["t_mono"].shape == (ticks,)
        assert data["state"].shape == (ticks,)
        assert (
            data["state"][:ramp_ticks].tolist()
            == ["RAMP_TO_START"] * ramp_ticks
        )
        assert (
            data["state"][ramp_ticks : ramp_ticks + ready_ticks].tolist()
            == ["READY"] * ready_ticks
        )
        assert (
            data["state"][ramp_ticks + ready_ticks : ramp_ticks + ready_ticks + 50].tolist()
            == ["HOLD"] * 50
        )
        assert data["state"][-1] == "TRACK"
        assert data["frame"].shape == (ticks,)
        assert np.all(data["frame"][: ramp_ticks + ready_ticks + 50] == 0)
        assert data["frame"][-1] == 1
        assert data["q"].shape == (ticks, JOINT_COUNT)
        assert data["dq"].shape == (ticks, JOINT_COUNT)
        assert data["tau"].shape == (ticks, JOINT_COUNT)
        assert data["target"].shape == (ticks, JOINT_COUNT)
        assert data["raw_action"].shape == (ticks, JOINT_COUNT)
        assert data["pen_pose"].shape == (ticks, 7)
        assert data["pose_age_s"].shape == (ticks,)
        assert data["max_temp_c"].shape == (ticks,)
        assert data["state_seq"].dtype == np.int64
        assert data["state_seq"].shape == (ticks,)
        assert np.all(np.diff(data["state_seq"]) > 0)
        assert data["raw_pen_pose"].shape == (ticks, 7)
        assert data["pose_mode"].shape == (ticks,)
        assert data["pose_directed"].dtype == np.bool_
        assert data["pose_directed"].shape == (ticks,)
        assert not data["pose_directed"][: ramp_ticks + 1].any()
        assert data["pose_directed"][ramp_ticks + 1 :].all()
        assert data["temperatures_max_per_motor"].shape == (
            ticks,
            JOINT_COUNT,
        )
        assert np.all(data["temperatures_max_per_motor"] == 36.0)
        assert str(data["clip_id"]) == "clip_test"
        assert str(data["stop_reason"]) == "clip complete"
        assert data["joint_names"].tolist() == list(DEX5S_JOINT_ORDER)
        np.testing.assert_array_equal(data["kp_vec"], np.full(JOINT_COUNT, 2.0))
        np.testing.assert_array_equal(data["kd_vec"], np.full(JOINT_COUNT, 0.10))
        np.testing.assert_array_equal(
            data["ref_joint_pos_0"],
            np.asarray(reference.joint_pos[0], dtype=np.float64),
        )
        np.testing.assert_array_equal(
            data["raw_action"][: ramp_ticks + ready_ticks],
            np.zeros((ramp_ticks + ready_ticks, JOINT_COUNT), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            data["raw_action"][ramp_ticks + ready_ticks :],
            np.tile(raw, (policy_ticks, 1)),
        )
        np.testing.assert_array_equal(
            data["target"],
            np.stack([item["target"] for item in hand.sent]),
        )
        assert np.isnan(data["pen_pose"][:ramp_ticks]).all()
        assert np.isnan(data["pose_age_s"][:ramp_ticks]).all()
        assert np.isnan(data["raw_pen_pose"][:ramp_ticks]).all()
        assert data["pose_mode"][:ramp_ticks].tolist() == [""] * ramp_ticks
        assert np.isnan(data["pen_pose"][ramp_ticks]).all()
        assert np.isnan(data["pose_age_s"][ramp_ticks])
        assert np.isnan(data["raw_pen_pose"][ramp_ticks]).all()
        assert data["pose_mode"][ramp_ticks] == ""
        assert np.isfinite(data["pen_pose"][ramp_ticks + 1]).all()
        assert np.isfinite(data["raw_pen_pose"][ramp_ticks + 1]).all()
        assert data["pose_age_s"][ramp_ticks + 1] >= 0.0
        assert data["pose_mode"][ramp_ticks + 1] == "cylinder"
        np.testing.assert_allclose(
            data["raw_pen_pose"][ramp_ticks + 1],
            pose.sample.pose_xyzw,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            data["pen_pose"][ramp_ticks + 1],
            pose.sample.pose_xyzw,
            atol=1e-7,
        )
        assert np.all(data["max_temp_c"] == 36.0)
    assert "telemetry: saved" in output.getvalue()

    log_dir = tmp_path / "nested" / "logs"
    dir_hand = FakeHand()
    dir_loop, _, dir_output, _ = make_loop(
        reference,
        config=make_config(log_path=log_dir),
        hand=dir_hand,
    )
    assert dir_loop.run().state is DeploymentState.DONE
    saved = list(log_dir.glob("*_clip_test.npz"))
    assert len(saved) == 1
    assert "telemetry: saved" in dir_output.getvalue()


@pytest.mark.parametrize(
    ("phase", "position", "message", "ticks"),
    [
        ("HOLD", [0.02, 0.10, -0.09], "Pen dropped below palm", 1),
        ("TRACK", [0.02, 0.10, -0.09], "Pen dropped below palm", 51),
        ("HOLD", [0.30, 0.10, 0.05], "Pen left workspace", 1),
    ],
)
def test_pen_drop_and_workspace_exit_abort_and_release_zero_torque(
    phase, position, message, ticks
):
    reference = make_reference(frames=3)
    q0 = np.zeros(JOINT_COUNT)
    config = make_config(
        move_ease_s=0.1, hold_s=1.0, return_to_neutral=True
    )
    pose = FakePose(reference_sample(reference))
    box = {}
    triggered = {"done": False}

    def on_act(policy, index):
        if triggered["done"]:
            return
        state = box["loop"].state
        if state is DeploymentState.HOLD and phase == "HOLD":
            pose.sample = reference_sample(
                reference, position=np.asarray(position, dtype=np.float32)
            )
            triggered["done"] = True
        elif state is DeploymentState.TRACK and phase == "TRACK":
            pose.sample = reference_sample(
                reference, position=np.asarray(position, dtype=np.float32)
            )
            triggered["done"] = True

    hand = FakeHand(q=q0, track_command=False)
    policy = FakePolicy(on_act=on_act)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        pose=pose,
        policy=policy,
    )
    box["loop"] = loop

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, PenDropFault)
    assert message in str(result.fault)
    assert result.policy_ticks == ticks
    assert len(hand.sent) == ramp_len + ticks
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert message in output.getvalue()


def test_tracking_lead_never_exceeded_for_stalled_finger():
    reference = make_reference(frames=2)
    reference.joint_pos[:] = 0.5
    q0 = np.full(JOINT_COUNT, 0.5)
    ring = DEX5S_JOINT_ORDER.index("right_ring_finger_roll1_joint")
    config = make_config(
        hold_s=0.5, hold_max_speed_rad_s=8.0, max_tracking_lead_rad=0.40
    )
    hand = FakeHand(q=q0, track_command=False)
    policy = FakePolicy(default=np.ones(JOINT_COUNT, dtype=np.float32))
    loop, _, _, _ = make_loop(
        reference, config=config, hand=hand, policy=policy
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    policy_targets = np.stack([item["target"] for item in hand.sent])[
        _ramp_sample_count(q0, q0, 0.1) :
    ]
    assert policy_targets[:, ring].max() <= 0.5 + 0.40 + 1e-6
    assert policy_targets[:, ring].max() == pytest.approx(0.9, abs=1e-6)


def test_stalled_finger_slew_and_lead_conflict_aborts_and_releases():
    reference = make_reference(frames=1)
    reference.joint_pos[:] = 0.0
    ring = DEX5S_JOINT_ORDER.index("right_ring_finger_roll1_joint")
    reference.joint_pos[0, ring] = 1.0
    q0 = np.zeros(JOINT_COUNT)
    q0[ring] = 0.5
    config = make_config(
        move_ease_s=0.4,
        hold_s=1.0,
        hold_max_speed_rad_s=1.5,
        max_tracking_lead_rad=0.40,
        return_to_neutral=True,
    )
    box = {}
    ramp_sends = {"count": 0}

    def on_send(hand, index):
        if box["loop"].state is DeploymentState.RAMP_TO_START:
            ramp_sends["count"] += 1

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference, config=config, hand=hand
    )
    box["loop"] = loop

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandFault)
    assert "Tracking lead guard conflict" in str(result.fault)
    assert "right_ring_finger_roll1_joint" in str(result.fault)
    assert "lag=" in str(result.fault)
    assert result.policy_ticks == 0
    assert ramp_sends["count"] > 0
    assert len(hand.sent) == ramp_sends["count"]
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert "Tracking lead guard conflict" in output.getvalue()


def test_tty_right_arrow_and_ramp_keys_do_not_start_policy(monkeypatch):
    reference = make_reference(frames=1)
    q0 = np.zeros(JOINT_COUNT)
    stream = _FakeTtyStream(fd=7, tty=True)
    monkeypatch.setattr(sys, "stdin", stream)
    _, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [b"c\x1b[C", b"\x1b[C"]
    )
    fake_select.readable = True
    config = make_config(wait_for_confirmation=True)
    box = {}
    ready_sends = {"count": 0}

    def on_send(hand, index):
        if box["loop"].state is DeploymentState.READY:
            ready_sends["count"] += 1
            if ready_sends["count"] == 3:
                fake_os.chunks.append(b"c")

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        input_fn=loop_module._DEFAULT_INPUT,
    )
    box["loop"] = loop

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.reason == "clip complete"
    assert result.policy_ticks > 0
    assert ready_sends["count"] == 3
    assert "state READY -> HOLD" in output.getvalue()


def test_finish_tick_overrun_before_deadline_reset():
    loop, time_source, _, _ = make_loop()
    loop._deadline = 1.0
    time_source.now = 1.25

    with pytest.raises(LoopOverrun):
        loop._finish_tick()

    assert loop._deadline == 1.0


def test_post_send_stall_before_deadline_reset_triggers_loop_overrun():
    reference = make_reference(frames=1)
    config = make_config(move_ease_s=0.1, neutral_ease_s=0.1)
    time_source = FakeTime()
    delayed = {"done": False}

    class DelayedOutput(io.StringIO):
        def write(self, text):
            written = super().write(text)
            if not delayed["done"] and "ready: pen dist=" in text:
                delayed["done"] = True
                time_source.now += 0.25
            return written

    hand = FakeHand(track_command=False)
    loop, _, _, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        time_source=time_source,
        output=DelayedOutput(),
        wait_for_confirmation=True,
        key_poller=lambda: None,
    )

    result = loop.run()

    ramp_len = _ramp_sample_count(
        np.clip(np.zeros(JOINT_COUNT), LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, LoopOverrun)
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len + 1
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_non_tty_stdin_stringio_starts_and_stops_during_hold(monkeypatch):
    reference = make_reference(frames=2)
    monkeypatch.setattr(sys, "stdin", io.StringIO("c\nq\n"))
    config = make_config(wait_for_confirmation=True)
    hand = FakeHand(track_command=False)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        input_fn=loop_module._DEFAULT_INPUT,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator stop ('b')"
    assert result.policy_ticks == 1
    assert "state READY -> HOLD" in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_non_tty_stdin_pipe_starts_and_stops_during_track(monkeypatch):
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"c\n")

        class PipeStdin:
            def isatty(self):
                return False

            def fileno(self):
                return read_fd

        monkeypatch.setattr(sys, "stdin", PipeStdin())
        reference = make_reference(frames=3)
        config = make_config(wait_for_confirmation=True, hold_s=1.0)
        box = {}
        sent_q = {"done": False}

        def on_send(hand, index):
            if (
                not sent_q["done"]
                and box["loop"].state is DeploymentState.TRACK
            ):
                os.write(write_fd, b"q\n")
                sent_q["done"] = True

        hand = FakeHand(track_command=False, on_send=on_send)
        loop, _, output, _ = make_loop(
            reference,
            config=config,
            hand=hand,
            input_fn=loop_module._DEFAULT_INPUT,
        )
        box["loop"] = loop

        result = loop.run()
    finally:
        os.close(read_fd)
        os.close(write_fd)

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator stop ('b')"
    assert result.policy_ticks == 51
    assert "state HOLD -> TRACK" in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_stalled_roll1_aborts_during_ramp_without_exceeding_tracking_lead():
    reference = make_reference(frames=1)
    reference.joint_pos[:] = 0.0
    ring = DEX5S_JOINT_ORDER.index("right_ring_finger_roll1_joint")
    reference.joint_pos[0, ring] = 1.0
    q0 = np.zeros(JOINT_COUNT)
    q0[ring] = 0.5
    config = make_config(move_ease_s=0.4, max_tracking_lead_rad=0.40)
    box = {}
    states = []

    def on_send(hand, index):
        states.append(box["loop"].state)
        sent = hand.sent[index]["target"]
        assert abs(sent[ring] - q0[ring]) <= 0.40 + 1e-9

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        wait_for_confirmation=True,
    )
    box["loop"] = loop

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandFault)
    assert "Tracking lead guard conflict" in str(result.fault)
    assert "right_ring_finger_roll1_joint" in str(result.fault)
    assert "lag=" in str(result.fault)
    assert result.policy_ticks == 0
    assert states and all(state is DeploymentState.RAMP_TO_START for state in states)
    assert hand.release_calls == 1
    assert hand.close_calls == 1
    assert "Tracking lead guard conflict" in output.getvalue()


def test_stalled_roll1_aborts_during_ready_without_exceeding_tracking_lead():
    reference = make_reference(frames=1)
    reference.joint_pos[:] = 0.0
    ring = DEX5S_JOINT_ORDER.index("right_ring_finger_roll1_joint")
    reference.joint_pos[0, ring] = 1.0
    q0 = np.zeros(JOINT_COUNT)
    q0[ring] = 1.0
    config = make_config(
        move_ease_s=0.4, max_tracking_lead_rad=0.40, wait_for_confirmation=True
    )
    box = {}
    states = []
    stalled = {"done": False}

    def on_send(hand, index):
        states.append(box["loop"].state)
        measured = hand.read_q_history[-1]
        sent = hand.sent[index]["target"]
        assert abs(sent[ring] - measured[ring]) <= 0.40 + 1e-9
        if box["loop"].state is DeploymentState.READY and not stalled["done"]:
            stalled["done"] = True
            hand.q[ring] = 0.5

    hand = FakeHand(q=q0, track_command=True, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        wait_for_confirmation=True,
        key_poller=lambda: None,
    )
    box["loop"] = loop

    result = loop.run()

    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, HandFault)
    assert "Tracking lead guard conflict" in str(result.fault)
    assert "right_ring_finger_roll1_joint" in str(result.fault)
    assert result.policy_ticks == 0
    assert DeploymentState.READY in states
    assert DeploymentState.HOLD not in states
    assert "state RAMP_TO_START -> READY" in output.getvalue()
    assert "state READY -> HOLD" not in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1


def test_tty_split_right_arrow_across_ready_does_not_start_policy(monkeypatch):
    reference = make_reference(frames=1)
    q0 = np.zeros(JOINT_COUNT)
    stream = _FakeTtyStream(fd=7, tty=True)
    monkeypatch.setattr(sys, "stdin", stream)
    _, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [b"\x1b"], tty=True, fd=7
    )
    fake_select.readable = True
    config = make_config(wait_for_confirmation=True)
    box = {}
    ready_sends = {"count": 0}

    def on_send(hand, index):
        if box["loop"].state is DeploymentState.READY:
            ready_sends["count"] += 1
            if ready_sends["count"] == 1:
                fake_os.chunks.append(b"[C")
            elif ready_sends["count"] == 3:
                fake_os.chunks.append(b"c")

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        input_fn=loop_module._DEFAULT_INPUT,
    )
    box["loop"] = loop

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.reason == "clip complete"
    assert result.policy_ticks > 0
    assert ready_sends["count"] == 3
    assert "state READY -> HOLD" in output.getvalue()


@pytest.mark.parametrize("wait_for_confirmation", [True, False])
@pytest.mark.parametrize("key", [b"b", b"q"])
def test_tty_stop_key_after_last_ramp_tick_not_swallowed_by_ready(
    monkeypatch, wait_for_confirmation, key
):
    reference = make_reference(frames=1)
    q0 = np.zeros(JOINT_COUNT)
    stream = _FakeTtyStream(fd=7, tty=True)
    monkeypatch.setattr(sys, "stdin", stream)
    _, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [], tty=True, fd=7
    )
    config = make_config(wait_for_confirmation=wait_for_confirmation)
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == ramp_len - 1:
            fake_os.chunks.append(key)
            fake_select.readable = True

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        input_fn=loop_module._DEFAULT_INPUT,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator stop ('b')"
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len
    assert "state RAMP_TO_START -> READY" in output.getvalue()
    assert "state READY -> HOLD" not in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1


@pytest.mark.parametrize("key", [b"b", b"q"])
def test_tty_lone_esc_then_stop_key_after_timeout_stops_cleanly(monkeypatch, key):
    reference = make_reference(frames=1)
    q0 = np.zeros(JOINT_COUNT)
    stream = _FakeTtyStream(fd=7, tty=True)
    monkeypatch.setattr(sys, "stdin", stream)
    _, _, _, fake_select, fake_os = _install_fake_terminal(
        monkeypatch, [], tty=True, fd=7
    )
    config = make_config(move_ease_s=0.1, wait_for_confirmation=False)
    ramp_len = _ramp_sample_count(
        np.clip(q0, LIMITS[:, 0], LIMITS[:, 1]),
        np.clip(reference.joint_pos[0], LIMITS[:, 0], LIMITS[:, 1]),
        0.1,
    )

    def on_send(hand, index):
        if index == 0:
            fake_os.chunks.append(b"\x1b")
            fake_select.readable = True
        elif index == ramp_len - 1:
            fake_os.chunks.append(key)
            fake_select.readable = True

    hand = FakeHand(q=q0, track_command=False, on_send=on_send)
    loop, _, output, _ = make_loop(
        reference,
        config=config,
        hand=hand,
        input_fn=loop_module._DEFAULT_INPUT,
    )

    result = loop.run()

    assert result.state is DeploymentState.DONE
    assert result.fault is None
    assert result.reason == "operator stop ('b')"
    assert result.policy_ticks == 0
    assert len(hand.sent) == ramp_len
    assert "state RAMP_TO_START -> READY" in output.getvalue()
    assert "state READY -> HOLD" not in output.getvalue()
    assert hand.release_calls == 1
    assert hand.close_calls == 1
