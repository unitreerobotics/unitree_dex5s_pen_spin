# SPDX-License-Identifier: BSD-3-Clause
"""Hardware-free checks for Dex5s DDS transport, watchdog, and target guard."""

import io
import logging
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest

import unitree_dex5s_pen_spin.deploy.hand as hand_module
from unitree_dex5s_pen_spin.deploy.hand import (
    COMMAND_TOPIC,
    MODEL_SIGNS,
    MODEL_TO_WIRE,
    NUM_JOINTS,
    STATE_TOPIC,
    WIRE_JOINT_ORDER,
    WIRE_TO_MODEL,
    Dex5sDdsHand,
    HandFault,
    HandState,
    HandTimeout,
    TargetGuard,
    model_to_wire,
    wire_to_model,
)
from unitree_dex5s_pen_spin.deploy.safety import SafetyFault, TakeoverFault
from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER


class FakeMotorCmd:
    def __init__(self, mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, reserve=0):
        self.mode = mode
        self.q = q
        self.dq = dq
        self.tau = tau
        self.kp = kp
        self.kd = kd
        self.reserve = reserve


class FakeHandCmd:
    def __init__(self, motor_cmd, reserve):
        self.motor_cmd = motor_cmd
        self.reserve = list(reserve)


class FakeHandState:
    pass


def command_snapshot(message):
    return {
        "reserve": list(message.reserve),
        "motors": [
            {
                "mode": motor.mode,
                "q": motor.q,
                "dq": motor.dq,
                "tau": motor.tau,
                "kp": motor.kp,
                "kd": motor.kd,
                "reserve": motor.reserve,
            }
            for motor in message.motor_cmd
        ],
    }


class FakePublisher:
    instances = []
    fail_writes = False
    write_gate = None

    def __init__(self, topic, message_type):
        self.topic = topic
        self.message_type = message_type
        self.writes = []
        self.inited = False
        self.closed = False
        FakePublisher.instances.append(self)

    def Init(self):
        self.inited = True

    def Write(self, sample, timeout=None):
        gate = FakePublisher.write_gate
        if gate is not None:
            gate(sample)
        if FakePublisher.fail_writes:
            return False
        self.writes.append(command_snapshot(sample))
        return True

    def Close(self):
        self.closed = True


class FakeSubscriber:
    instances = []
    startup_messages = []

    def __init__(self, topic, message_type):
        self.topic = topic
        self.message_type = message_type
        self.handler = None
        self.inited = False
        self.closed = False
        FakeSubscriber.instances.append(self)

    def Init(self, handler=None, queueLen=0):
        self.handler = handler
        self.inited = True
        for message in list(FakeSubscriber.startup_messages):
            handler(message)

    def Close(self):
        self.closed = True


def make_state(
    *,
    count=NUM_JOINTS,
    q=None,
    dq=None,
    tau=None,
    temperatures=None,
    motorstates=None,
    error=(0, 0),
):
    q = np.zeros(count) if q is None else np.asarray(q, dtype=np.float64)
    dq = np.zeros(count) if dq is None else np.asarray(dq, dtype=np.float64)
    tau = np.zeros(count) if tau is None else np.asarray(tau, dtype=np.float64)
    if temperatures is None:
        temperatures = [[35.0, 36.0] for _ in range(count)]
    if motorstates is None:
        motorstates = np.zeros(count, dtype=np.int64)
    motorstates = np.asarray(motorstates, dtype=np.int64)
    motors = [
        SimpleNamespace(
            q=float(q[index]),
            dq=float(dq[index]),
            tau_est=float(tau[index]),
            temperature=temperatures[index],
            motorstate=int(motorstates[index]),
        )
        for index in range(count)
    ]
    return SimpleNamespace(motor_state=motors, error=list(error))


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch):
    FakePublisher.instances = []
    FakePublisher.fail_writes = False
    FakePublisher.write_gate = None
    FakeSubscriber.instances = []
    FakeSubscriber.startup_messages = []
    factory_calls = []

    def ChannelFactoryInitialize(domain_id=0, interface=None):
        factory_calls.append((domain_id, interface))

    channel = types.ModuleType("unitree_sdk2py.core.channel")
    channel.ChannelFactoryInitialize = ChannelFactoryInitialize
    channel.ChannelPublisher = FakePublisher
    channel.ChannelSubscriber = FakeSubscriber
    core = types.ModuleType("unitree_sdk2py.core")
    core.channel = channel
    dds = types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg.dds_")
    dds.HandCmd_ = FakeHandCmd
    dds.HandState_ = FakeHandState
    dds.MotorCmd_ = FakeMotorCmd
    msg = types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg")
    msg.dds_ = dds
    hg = types.ModuleType("unitree_sdk2py.idl.unitree_hg")
    hg.msg = msg
    idl = types.ModuleType("unitree_sdk2py.idl")
    idl.unitree_hg = hg
    sdk = types.ModuleType("unitree_sdk2py")
    sdk.core = core
    sdk.idl = idl
    modules = {
        "unitree_sdk2py": sdk,
        "unitree_sdk2py.core": core,
        "unitree_sdk2py.core.channel": channel,
        "unitree_sdk2py.idl": idl,
        "unitree_sdk2py.idl.unitree_hg": hg,
        "unitree_sdk2py.idl.unitree_hg.msg": msg,
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": dds,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(hand_module, "_DDS_FACTORY_KEY", None)
    yield SimpleNamespace(factory_calls=factory_calls)


def connect_hand(**kwargs):
    hand = Dex5sDdsHand(**kwargs)
    hand.connect()
    return hand


@pytest.mark.parametrize("value", [0.0, -1.0, 120.1, float("nan"), float("inf")])
def test_init_rejects_invalid_temperature_limit(value):
    with pytest.raises(ValueError, match="temperature_limit_c"):
        Dex5sDdsHand(temperature_limit_c=value)


def test_wire_order_is_name_based_permutation_with_identity_signs():
    assert NUM_JOINTS == 22
    assert COMMAND_TOPIC == "rt/dex5/right/cmd"
    assert STATE_TOPIC == "rt/dex5/right/state"
    assert len(WIRE_JOINT_ORDER) == 22
    assert set(WIRE_JOINT_ORDER) == set(DEX5S_JOINT_ORDER)
    assert WIRE_JOINT_ORDER[:12] == tuple(
        f"right_{finger}_finger_{joint}_joint"
        for finger in ("index", "middle", "ring")
        for joint in ("roll1", "yaw", "roll2", "roll3")
    )
    assert WIRE_JOINT_ORDER[12:17] == tuple(
        f"right_little_finger_{joint}_joint"
        for joint in ("pitch", "roll1", "yaw", "roll2", "roll3")
    )
    assert WIRE_JOINT_ORDER[17:] == tuple(
        f"right_thumb_{joint}_joint" for joint in ("pitch", "roll", "yaw1", "yaw2", "yaw3")
    )
    assert (MODEL_SIGNS == 1.0).all()
    assert MODEL_TO_WIRE[0] == 17
    assert MODEL_TO_WIRE[5] == 0
    assert MODEL_TO_WIRE[17] == 12
    assert sorted(MODEL_TO_WIRE) == list(range(22))
    assert all(WIRE_JOINT_ORDER[MODEL_TO_WIRE[i]] == DEX5S_JOINT_ORDER[i] for i in range(22))
    assert sorted(WIRE_TO_MODEL) == list(range(22))
    values = np.arange(22, dtype=np.float64)
    wire = model_to_wire(values)
    assert [wire[MODEL_TO_WIRE[i]] for i in range(22)] == list(values)
    np.testing.assert_allclose(wire_to_model(wire), values)


def test_connect_topics_command_message_and_state_mapping():
    wire_q = np.linspace(-0.3, 0.3, 22)
    wire_dq = np.linspace(-1.0, 1.0, 22)
    wire_tau = np.linspace(0.0, 0.5, 22)
    temperatures = (np.arange(44, dtype=np.float64).reshape(22, 2) * 0.5) + 20.0
    FakeSubscriber.startup_messages = [
        make_state(
            q=wire_q,
            dq=wire_dq,
            tau=wire_tau,
            temperatures=temperatures.tolist(),
        )
    ]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    subscriber = FakeSubscriber.instances[-1]
    assert publisher.topic == "rt/dex5/right/cmd"
    assert subscriber.topic == "rt/dex5/right/state"
    assert publisher.inited and subscriber.inited
    assert hand.connected
    assert hand.fault is None
    assert len(hand._message.motor_cmd) == 22
    assert hand._message.reserve == [0, 0, 0, 0]
    assert all(motor.mode == 0 for motor in hand._message.motor_cmd)

    state = hand.read_fresh()
    assert isinstance(state, HandState)
    np.testing.assert_allclose(state.q, wire_to_model(wire_q))
    np.testing.assert_allclose(state.dq, wire_to_model(wire_dq))
    np.testing.assert_allclose(state.tau, wire_to_model(wire_tau))
    np.testing.assert_allclose(state.temperatures_wire, temperatures)
    assert state.max_temperature_c == pytest.approx(temperatures.max())
    assert state.seq == 1
    assert abs(state.stamp_mono - time.monotonic()) < 1.0
    assert hand.read_fresh(last_seq=0) is state


def test_factory_guard_allows_one_key_and_rejects_switching(fake_sdk):
    FakeSubscriber.startup_messages = [make_state()]
    first = connect_hand(interface="lo", domain_id=0)
    second = connect_hand(interface="lo", domain_id=0)
    assert fake_sdk.factory_calls == [(0, "lo")]
    assert len(FakePublisher.instances) == 2
    third = Dex5sDdsHand(interface="eth0", domain_id=0)
    with pytest.raises(RuntimeError, match="cannot switch"):
        third.connect()
    assert fake_sdk.factory_calls == [(0, "lo")]
    assert len(FakePublisher.instances) == 2
    first.close()
    second.close()


FAULT_CASES = [
    ("motor_count", lambda: make_state(count=21), "Expected 22 Dex5s motors"),
    (
        "nonfinite_q",
        lambda: make_state(q=np.r_[np.nan, np.zeros(21)]),
        "non-finite",
    ),
    (
        "nonfinite_dq",
        lambda: make_state(dq=np.r_[np.inf, np.zeros(21)]),
        "non-finite",
    ),
    (
        "nonfinite_tau",
        lambda: make_state(tau=np.r_[np.nan, np.zeros(21)]),
        "non-finite",
    ),
    (
        "temperature_shape",
        lambda: make_state(temperatures=[[35.0, 36.0]] * 21 + [[35.0]]),
        "temperature",
    ),
    (
        "nonfinite_temperature",
        lambda: make_state(temperatures=np.full((22, 2), np.nan)),
        "temperature",
    ),
    (
        "motorstate",
        lambda: make_state(motorstates=np.r_[0, 4, np.zeros(20)]),
        "motorstate",
    ),
    ("hand_error", lambda: make_state(error=(0, 8)), "error"),
    ("empty_error", lambda: make_state(error=()), "error"),
    (
        "missing_error_field",
        lambda: SimpleNamespace(motor_state=make_state().motor_state),
        "Malformed",
    ),
    (
        "over_temperature",
        lambda: make_state(temperatures=np.full((22, 2), 120.0)),
        "temperature",
    ),
]


@pytest.mark.parametrize(("name", "factory", "message"), FAULT_CASES, ids=[c[0] for c in FAULT_CASES])
def test_callback_faults_latch_first_fault(name, factory, message):
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand(temperature_limit_c=120.0)
    subscriber = FakeSubscriber.instances[-1]
    before = time.monotonic()
    subscriber.handler(factory())
    after = time.monotonic()
    assert isinstance(hand.fault, HandFault)
    assert before <= hand.fault.stamp_mono <= after
    with pytest.raises(HandFault, match=message) as raised:
        hand.read_fresh()
    assert raised.value is hand.fault
    assert isinstance(hand.fault, SafetyFault)
    # A later valid state cannot clear or overwrite the latched fault.
    subscriber.handler(make_state())
    with pytest.raises(HandFault) as repeated:
        hand.read_fresh()
    assert repeated.value is hand.fault
    with pytest.raises(HandFault):
        hand.send(np.zeros(22))
    hand.close()


def test_runtime_watchdog_timeout_is_hand_timeout():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    subscriber = FakeSubscriber.instances[-1]
    subscriber.handler(make_state(error=(0, 4)))
    with pytest.raises(HandFault, match="error"):
        hand.read_fresh()
    with pytest.raises(HandFault) as repeated:
        hand.read_fresh()
    assert repeated.value is hand.fault
    assert not isinstance(hand.fault, HandTimeout)
    assert issubclass(HandTimeout, HandFault)


def test_connect_startup_fault_and_timeout_close_channels():
    FakeSubscriber.startup_messages = [make_state(count=21)]
    hand = Dex5sDdsHand()
    with pytest.raises(HandFault, match="Expected 22 Dex5s motors"):
        hand.connect()
    assert not hand.connected
    assert FakeSubscriber.instances[-1].closed
    assert FakePublisher.instances[-1].closed
    assert FakePublisher.instances[-1].writes == []

    FakeSubscriber.startup_messages = []
    timed_out = Dex5sDdsHand()
    with pytest.raises(HandTimeout, match="No Dex5s state"):
        timed_out.connect(startup_timeout=0.01)
    assert not timed_out.connected
    assert isinstance(timed_out.fault, HandTimeout)
    assert FakeSubscriber.instances[-1].closed
    assert FakePublisher.instances[-1].closed
    assert FakePublisher.instances[-1].writes == []


def test_connect_rejects_double_connection():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    with pytest.raises(RuntimeError, match="already connected"):
        hand.connect()
    hand.close()


def test_read_fresh_sequence_advancement_and_staleness():
    FakeSubscriber.startup_messages = [make_state(q=np.zeros(22))]
    hand = connect_hand()
    subscriber = FakeSubscriber.instances[-1]
    first = hand.read_fresh()
    assert first.seq == 1
    subscriber.handler(make_state(q=np.ones(22)))
    second = hand.read_fresh(last_seq=first.seq)
    assert second.seq == 2
    np.testing.assert_allclose(second.q, wire_to_model(np.ones(22)))

    with pytest.raises(HandTimeout, match="stalled"):
        hand.read_fresh(last_seq=second.seq, timeout=0.0)
    hand.close()

    FakeSubscriber.startup_messages = [make_state()]
    stale = connect_hand(state_timeout_s=0.01)
    time.sleep(0.02)
    with pytest.raises(HandTimeout, match="age"):
        stale.read_fresh()
    stale.close()

    unconnected = Dex5sDdsHand()
    with pytest.raises(RuntimeError, match="not connected"):
        unconnected.read_fresh()
    with pytest.raises(RuntimeError, match="not connected"):
        unconnected.send(np.zeros(22))
    unconnected.release()
    unconnected.close()


def test_send_maps_targets_and_per_joint_gains_to_wire_order():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    target = np.linspace(-0.4, 0.4, 22)
    kp = np.linspace(1.0, 3.0, 22)
    kd = np.linspace(0.05, 0.25, 22)
    hand.send(target, kp=kp, kd=kd)
    assert hand.commanded
    assert len(publisher.writes) == 1
    snapshot = publisher.writes[0]
    assert snapshot["reserve"] == [0, 0, 0, 0]
    wire_target = model_to_wire(target)
    wire_kp = model_to_wire(kp)
    wire_kd = model_to_wire(kd)
    assert len(snapshot["motors"]) == 22
    for index, motor in enumerate(snapshot["motors"]):
        assert motor["mode"] == 1
        assert motor["q"] == pytest.approx(wire_target[index])
        assert motor["dq"] == 0.0
        assert motor["tau"] == 0.0
        assert motor["kp"] == pytest.approx(wire_kp[index])
        assert motor["kd"] == pytest.approx(wire_kd[index])
        assert motor["reserve"] == 0
    np.testing.assert_allclose(hand.last_command, target)

    hand.send(target, kp=2.0, kd=0.1)
    assert len(publisher.writes) == 2
    assert all(
        motor["kp"] == pytest.approx(2.0) and motor["kd"] == pytest.approx(0.1)
        for motor in publisher.writes[1]["motors"]
    )
    with pytest.raises(ValueError):
        hand.send(np.zeros(21))
    bad = np.zeros(22)
    bad[0] = np.nan
    with pytest.raises(ValueError):
        hand.send(bad)
    with pytest.raises(ValueError):
        hand.send(np.zeros(22), kp=-1.0)
    with pytest.raises(ValueError):
        hand.send(np.zeros(22), kd=np.zeros(21))
    hand.close()


def test_send_write_failure_latches_fault():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    FakePublisher.fail_writes = True
    with pytest.raises(HandFault, match="write failed"):
        hand.send(np.zeros(22))
    assert hand.commanded
    assert isinstance(hand.fault, HandFault)
    with pytest.raises(HandFault):
        hand.send(np.zeros(22))
    assert publisher.writes == []
    FakePublisher.fail_writes = False
    hand.close()


def test_release_sets_zero_mode_and_close_is_idempotent():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    subscriber = FakeSubscriber.instances[-1]
    hand.send(np.full(22, 0.2), kp=2.0, kd=0.1)
    hand.release()
    hand.release()
    assert len(publisher.writes) == 3
    for snapshot in publisher.writes[1:]:
        assert snapshot["reserve"] == [0, 0, 0, 0]
        assert all(
            motor["mode"] == 0
            and motor["q"] == 0.0
            and motor["dq"] == 0.0
            and motor["tau"] == 0.0
            and motor["kp"] == 0.0
            and motor["kd"] == 0.0
            for motor in snapshot["motors"]
        )
    hand.close()
    assert publisher.closed and subscriber.closed
    assert not hand.connected
    count = len(publisher.writes)
    hand.close()
    hand.release()
    assert len(publisher.writes) == count


def test_close_without_send_emits_no_command_packets():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    subscriber = FakeSubscriber.instances[-1]
    hand.close()
    assert hand.commanded is False
    assert publisher.writes == []
    assert publisher.closed and subscriber.closed
    assert not hand.connected


def test_explicit_release_without_send_publishes_mode_zero_once():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    hand.release()
    assert len(publisher.writes) == 1
    assert all(
        motor["mode"] == 0 and motor["kp"] == 0.0 and motor["kd"] == 0.0
        for motor in publisher.writes[0]["motors"]
    )
    hand.close()
    assert len(publisher.writes) == 1


def test_preflight_takeover_refusal_emits_zero_mode1_and_zero_mode0_packets():
    from unitree_dex5s_pen_spin.deploy.config import DeploymentConfig
    from unitree_dex5s_pen_spin.deploy.loop import DeploymentLoop, DeploymentState
    from unitree_dex5s_pen_spin.deploy.obs import encode_pen_pose_6d
    from unitree_dex5s_pen_spin.deploy.pose import PoseSample
    from unitree_dex5s_pen_spin.deploy.reference import ClipReference

    joint_pos = np.zeros((1, NUM_JOINTS), dtype=np.float32)
    object_pose = np.array(
        [[0.02, 0.10, 0.05, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32
    )
    pen_features = np.stack(
        [encode_pen_pose_6d(object_pose[0])], axis=0
    ).astype(np.float32)
    link_pos = np.zeros((1, 21, 3), dtype=np.float32)
    command = np.concatenate(
        (joint_pos, pen_features, link_pos.reshape(1, -1)), axis=1
    ).astype(np.float32)
    reference = ClipReference(
        clip_id="clip_test",
        joint_pos=joint_pos,
        object_pose=object_pose,
        pen_features=pen_features,
        link_pos=link_pos,
        command=command,
    )

    class AnyPose:
        def connect(self):
            pass

        def poll(self, now=None, mono=None):
            return PoseSample(
                position=object_pose[0][:3].astype(np.float64),
                quaternion=object_pose[0][3:].astype(np.float64),
                timestamp=now,
                received=mono,
            )

        def close(self):
            pass

    q = np.zeros(NUM_JOINTS)
    q[0] = 5.0
    FakeSubscriber.startup_messages = [make_state(q=q)]
    hand = Dex5sDdsHand()
    limits = np.tile(np.array([-1.0, 1.0], dtype=np.float64), (NUM_JOINTS, 1))
    loop = DeploymentLoop(
        DeploymentConfig(wait_for_confirmation=False),
        reference,
        limits,
        object(),
        hand,
        AnyPose(),
        output=io.StringIO(),
    )
    result = loop.run()
    publisher = FakePublisher.instances[-1]
    assert result.state is DeploymentState.ESTOP
    assert isinstance(result.fault, TakeoverFault)
    assert publisher.writes == []


def test_read_only_hand_never_creates_or_writes_command_channel():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand(read_only=True)
    assert hand.read_only
    assert FakePublisher.instances == []
    subscriber = FakeSubscriber.instances[-1]
    assert subscriber.inited
    assert hand.connected
    assert hand._message is None
    state = hand.read_fresh()
    assert state.seq == 1
    with pytest.raises(RuntimeError, match="read-only"):
        hand.send(np.zeros(22))
    hand.release()
    hand.release()
    hand.close()
    assert subscriber.closed
    assert not hand.connected
    hand.close()
    hand.release()
    with pytest.raises(RuntimeError, match="read-only"):
        hand.send(np.zeros(22))


def test_close_waits_for_inflight_send_and_releases_last():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    entered = threading.Event()
    allow = threading.Event()

    def gate(sample):
        entered.set()
        assert allow.wait(2.0)

    FakePublisher.write_gate = gate
    errors = []

    def sender():
        try:
            hand.send(np.full(22, 0.3))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=sender)
    thread.start()
    assert entered.wait(2.0)
    closer = threading.Thread(target=hand.close)
    closer.start()
    closer.join(0.05)
    assert closer.is_alive()
    assert not publisher.closed
    allow.set()
    thread.join(2.0)
    closer.join(2.0)
    FakePublisher.write_gate = None
    assert not errors
    assert publisher.closed
    assert [snapshot["motors"][0]["mode"] for snapshot in publisher.writes] == [1, 0]
    assert all(motor["mode"] == 0 for motor in publisher.writes[-1]["motors"])
    with pytest.raises(RuntimeError, match="closed"):
        hand.send(np.zeros(22))


def test_send_cannot_interleave_with_close_release():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    hand.send(np.zeros(22))
    assert len(publisher.writes) == 1
    release_entered = threading.Event()
    allow_release = threading.Event()

    def gate(sample):
        snapshot = command_snapshot(sample)
        if all(motor["mode"] == 0 for motor in snapshot["motors"]):
            release_entered.set()
            assert allow_release.wait(2.0)

    FakePublisher.write_gate = gate
    closer = threading.Thread(target=hand.close)
    closer.start()
    assert release_entered.wait(2.0)
    errors = []

    def sender():
        try:
            hand.send(np.zeros(22))
        except Exception as exc:
            errors.append(exc)

    sender_thread = threading.Thread(target=sender)
    sender_thread.start()
    sender_thread.join(0.05)
    assert sender_thread.is_alive()
    assert not publisher.closed
    assert len(publisher.writes) == 1
    allow_release.set()
    closer.join(2.0)
    sender_thread.join(2.0)
    FakePublisher.write_gate = None
    assert publisher.closed
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "closed" in str(errors[0])
    assert [snapshot["motors"][0]["mode"] for snapshot in publisher.writes] == [1, 0]
    assert all(motor["mode"] == 0 for motor in publisher.writes[-1]["motors"])
    np.testing.assert_allclose(hand.last_command, np.zeros(22))


def test_send_rejects_missing_or_stale_feedback_before_writing():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    publisher = FakePublisher.instances[-1]
    with hand._state_lock:
        hand._state = None
    with pytest.raises(HandTimeout, match="No Dex5s state"):
        hand.send(np.zeros(22))
    assert hand.commanded is False
    assert publisher.writes == []
    assert isinstance(hand.fault, HandTimeout)
    hand.close()

    FakeSubscriber.startup_messages = [make_state()]
    stale = connect_hand(state_timeout_s=0.01)
    stale_publisher = FakePublisher.instances[-1]
    time.sleep(0.02)
    with pytest.raises(HandTimeout, match="age"):
        stale.send(np.zeros(22))
    assert stale_publisher.writes == []
    assert isinstance(stale.fault, HandTimeout)
    with pytest.raises(HandTimeout):
        stale.read_fresh()
    stale.close()


def test_state_callback_is_not_blocked_by_inflight_command_write():
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand()
    subscriber = FakeSubscriber.instances[-1]
    first = hand.read_fresh()
    publisher = FakePublisher.instances[-1]
    entered = threading.Event()
    allow = threading.Event()

    def gate(sample):
        entered.set()
        assert allow.wait(2.0)

    FakePublisher.write_gate = gate
    errors = []

    def sender():
        try:
            hand.send(np.zeros(22))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=sender)
    thread.start()
    assert entered.wait(2.0)
    before = time.monotonic()
    subscriber.handler(make_state(q=np.ones(22)))
    after = time.monotonic()
    second = hand.read_fresh(last_seq=first.seq, timeout=0.1)
    assert second.seq == 2
    assert before <= second.stamp_mono <= after
    np.testing.assert_allclose(second.q, wire_to_model(np.ones(22)))
    allow.set()
    thread.join(2.0)
    FakePublisher.write_gate = None
    assert not errors
    assert len(publisher.writes) == 1
    hand.close()


def test_sdk_path_is_added_before_import(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    FakeSubscriber.startup_messages = [make_state()]
    hand = connect_hand(sdk_path=str(tmp_path))
    assert str(tmp_path) in sys.path
    assert hand.connected
    hand.close()


def test_target_guard_takeover_clipping_rate_limit_and_counts(caplog):
    lower = np.full(22, -1.0)
    upper = np.full(22, 1.0)
    guard = TargetGuard(lower, upper)
    assert guard.max_step_rad == pytest.approx(0.16)
    np.testing.assert_allclose(guard.check_takeover(np.zeros(22)), np.zeros(22))
    assert guard.last_target is not None
    np.testing.assert_allclose(guard.last_target, np.zeros(22))

    sent = guard.apply(np.full(22, 0.5))
    np.testing.assert_allclose(sent, np.full(22, 0.16))
    assert guard.rate_limits == 1
    assert guard.limit_clips == 0
    assert guard.interventions == 1
    sent = guard.apply(np.full(22, 0.5))
    np.testing.assert_allclose(sent, np.full(22, 0.32))
    assert guard.rate_limits == 2
    assert guard.interventions == 2
    np.testing.assert_allclose(guard.last_target, sent)

    np.testing.assert_allclose(guard.apply(np.full(22, 2.0)), np.full(22, 0.48))
    assert guard.limit_clips == 1
    assert guard.rate_limits == 3
    assert guard.interventions == 3

    clipped = TargetGuard(lower, upper)
    np.testing.assert_allclose(clipped.check_takeover(np.full(22, 0.95)), np.full(22, 0.95))
    with caplog.at_level(logging.DEBUG, logger="unitree_dex5s_pen_spin.deploy.hand"):
        sent = clipped.apply(np.full(22, 1.5))
    np.testing.assert_allclose(sent, np.full(22, 1.0))
    assert clipped.limit_clips == 1
    assert clipped.rate_limits == 0
    assert clipped.interventions == 1
    assert "TargetGuard limit clip" in caplog.text
    assert "original=" in caplog.text and "sent=" in caplog.text
    assert all(record.levelno < logging.WARNING for record in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="unitree_dex5s_pen_spin.deploy.hand"):
        clipped.apply(np.full(22, 1.5))
    assert caplog.records == []

    fresh = TargetGuard(lower, upper)
    np.testing.assert_allclose(fresh.apply(np.full(22, 0.5)), np.full(22, 0.5))
    assert fresh.limit_clips == fresh.rate_limits == fresh.interventions == 0

    with pytest.raises(ValueError):
        clipped.apply(np.zeros(21))
    with pytest.raises(ValueError):
        clipped.apply(np.full(22, np.nan))


def test_target_guard_takeover_tolerance_and_validation():
    lower = np.full(22, -0.5)
    upper = np.full(22, 0.5)
    guard = TargetGuard(lower, upper, takeover_tolerance_rad=0.15)
    measured = np.zeros(22)
    measured[3] = -0.6
    clipped = guard.check_takeover(measured)
    expected = measured.copy()
    expected[3] = -0.5
    np.testing.assert_allclose(clipped, expected)
    np.testing.assert_allclose(guard.last_target, expected)

    outside = np.zeros(22)
    outside[3] = -0.66
    with pytest.raises(TakeoverFault, match=DEX5S_JOINT_ORDER[3]) as raised:
        guard.check_takeover(outside)
    assert isinstance(raised.value, SafetyFault)

    with pytest.raises(ValueError):
        guard.check_takeover(np.zeros(21))
    bad = np.zeros(22)
    bad[0] = np.nan
    with pytest.raises(ValueError):
        guard.check_takeover(bad)
    with pytest.raises(ValueError):
        TargetGuard(np.zeros(21), np.ones(21))
    with pytest.raises(ValueError):
        TargetGuard(np.ones(22), np.zeros(22))
    with pytest.raises(ValueError):
        TargetGuard(lower, upper, max_speed_rad_s=0.0)
    with pytest.raises(ValueError):
        TargetGuard(lower, upper, dt=0.0)
    with pytest.raises(ValueError):
        TargetGuard(lower, upper, takeover_tolerance_rad=-0.1)


def test_target_guard_elapsed_step_scaling():
    lower = np.full(NUM_JOINTS, -1.0)
    upper = np.full(NUM_JOINTS, 1.0)
    guard = TargetGuard(lower, upper, max_speed_rad_s=8.0, dt=0.02)
    guard.check_takeover(np.zeros(NUM_JOINTS))
    np.testing.assert_allclose(
        guard.apply(np.full(NUM_JOINTS, 0.5), dt=0.005),
        np.full(NUM_JOINTS, 0.04),
    )
    np.testing.assert_allclose(
        guard.apply(np.full(NUM_JOINTS, 0.5), dt=0.5),
        np.full(NUM_JOINTS, 0.20),
    )
    np.testing.assert_allclose(
        guard.apply(np.full(NUM_JOINTS, 0.5), dt=0.0),
        np.full(NUM_JOINTS, 0.20),
    )
    np.testing.assert_allclose(
        guard.apply(np.full(NUM_JOINTS, 0.5), dt=-0.01),
        np.full(NUM_JOINTS, 0.20),
    )
    assert guard.rate_limits == 4


def test_target_guard_per_call_speed_override_and_validation():
    lower = np.full(NUM_JOINTS, -1.0)
    upper = np.full(NUM_JOINTS, 1.0)
    guard = TargetGuard(lower, upper, max_speed_rad_s=8.0, dt=0.02)
    guard.check_takeover(np.zeros(NUM_JOINTS))
    np.testing.assert_allclose(
        guard.apply(np.full(NUM_JOINTS, 0.5), max_speed_rad_s=1.5),
        np.full(NUM_JOINTS, 0.03),
    )
    np.testing.assert_allclose(
        guard.apply(np.full(NUM_JOINTS, 0.5), max_speed_rad_s=8.0),
        np.full(NUM_JOINTS, 0.19),
    )
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_speed_rad_s"):
            guard.apply(np.full(NUM_JOINTS, 0.5), max_speed_rad_s=bad)


def test_target_guard_clip_002_zero_residual_has_no_limit_clipping_warnings(caplog):
    from unitree_dex5s_pen_spin.deploy.config import load_command_limits
    from unitree_dex5s_pen_spin.deploy.reference import load_clip_reference

    limits = load_command_limits()
    reference = load_clip_reference("clip_002")
    guard = TargetGuard(limits[:, 0], limits[:, 1])
    with caplog.at_level(
        logging.DEBUG, logger="unitree_dex5s_pen_spin.deploy.hand"
    ):
        for frame in reference.joint_pos:
            guard.apply(frame)
    assert guard.limit_clips == 0
    assert "TargetGuard limit clip" not in caplog.text
    assert all(record.levelno < logging.WARNING for record in caplog.records)


def test_target_guard_tracking_lead_never_exceeds_bound():
    lower = np.full(NUM_JOINTS, -1.0)
    upper = np.full(NUM_JOINTS, 1.0)
    guard = TargetGuard(lower, upper, max_speed_rad_s=8.0, dt=0.02)
    guard.check_takeover(np.full(NUM_JOINTS, 0.8))
    measured = np.full(NUM_JOINTS, 0.5)

    for _ in range(20):
        sent = guard.apply(
            np.full(NUM_JOINTS, 1.0),
            measured=measured,
            max_tracking_lead_rad=0.40,
        )
        assert np.all(np.abs(sent - measured) <= 0.40 + 1e-9)
    np.testing.assert_allclose(sent, np.full(NUM_JOINTS, 0.9), atol=1e-9)


def test_target_guard_tracking_lead_vector_clamps_only_named_joints():
    lower = np.full(NUM_JOINTS, -1.0)
    upper = np.full(NUM_JOINTS, 1.0)
    guard = TargetGuard(lower, upper, max_speed_rad_s=8.0, dt=0.02)
    guard.check_takeover(np.full(NUM_JOINTS, 0.5))
    measured = np.full(NUM_JOINTS, 0.5)
    ring = DEX5S_JOINT_ORDER.index("right_ring_finger_roll1_joint")
    lead = np.full(NUM_JOINTS, np.inf)
    lead[ring] = 0.10

    sent = guard.apply(
        np.full(NUM_JOINTS, 1.0),
        measured=measured,
        max_tracking_lead_rad=lead,
    )

    assert sent[ring] == pytest.approx(0.60)
    for index in range(NUM_JOINTS):
        if index != ring:
            assert sent[index] == pytest.approx(0.66)


def test_target_guard_rejects_slew_and_tracking_lead_conflict():
    lower = np.full(NUM_JOINTS, -1.0)
    upper = np.full(NUM_JOINTS, 1.0)
    guard = TargetGuard(lower, upper, max_speed_rad_s=8.0, dt=0.02)
    ring = DEX5S_JOINT_ORDER.index("right_ring_finger_roll1_joint")
    guard.last_target = np.full(NUM_JOINTS, 0.8)
    guard.last_target[ring] = 1.226
    measured = np.full(NUM_JOINTS, 0.5)

    with pytest.raises(HandFault, match="right_ring_finger_roll1_joint") as raised:
        guard.apply(
            np.full(NUM_JOINTS, 1.0),
            measured=measured,
            max_tracking_lead_rad=0.40,
        )

    message = str(raised.value)
    assert "Tracking lead guard conflict" in message
    assert "lag=0.726" in message
    assert guard.last_target[ring] == pytest.approx(1.226)


def test_target_guard_tracking_lead_validation():
    lower = np.full(NUM_JOINTS, -1.0)
    upper = np.full(NUM_JOINTS, 1.0)
    guard = TargetGuard(lower, upper)
    zeros = np.zeros(NUM_JOINTS)

    with pytest.raises(ValueError, match="measured is required"):
        guard.apply(zeros, max_tracking_lead_rad=0.4)
    with pytest.raises(ValueError, match="max_tracking_lead_rad"):
        guard.apply(zeros, measured=zeros, max_tracking_lead_rad=-0.1)
    with pytest.raises(ValueError, match="max_tracking_lead_rad"):
        guard.apply(
            zeros, measured=zeros, max_tracking_lead_rad=float("nan")
        )
    with pytest.raises(ValueError, match="max_tracking_lead_rad"):
        guard.apply(
            zeros,
            measured=zeros,
            max_tracking_lead_rad=np.zeros(NUM_JOINTS - 1),
        )
    with pytest.raises(ValueError, match="measured"):
        guard.apply(
            zeros, measured=np.zeros(NUM_JOINTS - 1), max_tracking_lead_rad=0.4
        )
