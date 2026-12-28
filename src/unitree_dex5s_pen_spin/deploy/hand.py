"""Direct DDS transport, feedback watchdog, and target guard for the Dex5s hand."""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

from .config import MAX_TEMPERATURE_LIMIT_C, TEMPERATURE_LIMIT_C
from .safety import SafetyFault, TakeoverFault

_LOG = logging.getLogger(__name__)

NUM_JOINTS = len(DEX5S_JOINT_ORDER)
COMMAND_TOPIC = "rt/dex5/right/cmd"
STATE_TOPIC = "rt/dex5/right/state"

WIRE_JOINT_ORDER = (
    *(
        f"right_{finger}_finger_{joint}_joint"
        for finger in ("index", "middle", "ring")
        for joint in ("roll1", "yaw", "roll2", "roll3")
    ),
    *(f"right_little_finger_{joint}_joint" for joint in ("pitch", "roll1", "yaw", "roll2", "roll3")),
    *(f"right_thumb_{joint}_joint" for joint in ("pitch", "roll", "yaw1", "yaw2", "yaw3")),
)
if len(WIRE_JOINT_ORDER) != NUM_JOINTS or set(WIRE_JOINT_ORDER) != set(DEX5S_JOINT_ORDER):
    raise ValueError("Wire joint order must be a permutation of DEX5S_JOINT_ORDER")

# Model joint index -> wire motor index, built by name rather than position.
MODEL_TO_WIRE = tuple(WIRE_JOINT_ORDER.index(name) for name in DEX5S_JOINT_ORDER)
WIRE_TO_MODEL = tuple(DEX5S_JOINT_ORDER.index(name) for name in WIRE_JOINT_ORDER)
# Production USD joint directions match the wire directions; do not apply clip flips here.
MODEL_SIGNS = np.ones(NUM_JOINTS, dtype=np.float64)

_DDS_FACTORY_KEY = None
_FACTORY_LOCK = threading.Lock()


def model_to_wire(values):
    """Map model-order joint values to wire motor order."""
    out = np.empty(NUM_JOINTS, dtype=np.float64)
    out[list(MODEL_TO_WIRE)] = np.asarray(values, dtype=np.float64) * MODEL_SIGNS
    return out


def wire_to_model(values):
    """Map wire-order motor values to model joint order."""
    return np.asarray(values, dtype=np.float64)[list(MODEL_TO_WIRE)] * MODEL_SIGNS


class HandFault(SafetyFault):
    """Raised when a latched Dex5s feedback or transport fault occurs."""

    def __init__(self, message, *, stamp_mono=None):
        super().__init__(message)
        self.stamp_mono = stamp_mono


class HandTimeout(HandFault):
    """Raised when Dex5s feedback is missing, stale, or stalled."""


@dataclass(frozen=True)
class HandState:
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    temperatures_wire: np.ndarray
    max_temperature_c: float
    seq: int
    stamp_mono: float


def _vector22(values, name):
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (NUM_JOINTS,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite vector of shape ({NUM_JOINTS},)")
    return vector


def _gain_vector(values, name):
    gains = np.asarray(values, dtype=np.float64)
    if gains.ndim == 0:
        gains = np.full(NUM_JOINTS, float(gains), dtype=np.float64)
    if gains.shape != (NUM_JOINTS,) or not np.isfinite(gains).all() or np.any(gains < 0.0):
        raise ValueError(f"{name} must be a finite non-negative scalar or vector of shape ({NUM_JOINTS},)")
    return gains


class Dex5sDdsHand:
    """Thread-safe DDS command/state bridge for the production right Dex5s hand."""

    def __init__(
        self,
        interface="lo",
        domain_id=0,
        *,
        sdk_path=None,
        temperature_limit_c=TEMPERATURE_LIMIT_C,
        state_timeout_s=0.2,
        read_only=False,
    ):
        if isinstance(domain_id, bool) or int(domain_id) != domain_id or int(domain_id) < 0:
            raise ValueError("domain_id must be a non-negative integer")
        if (
            not np.isfinite(temperature_limit_c)
            or not 0.0 < temperature_limit_c <= MAX_TEMPERATURE_LIMIT_C
        ):
            raise ValueError(
                f"temperature_limit_c must be finite and in "
                f"(0, {MAX_TEMPERATURE_LIMIT_C:.1f}]"
            )
        if not np.isfinite(state_timeout_s) or state_timeout_s <= 0:
            raise ValueError("state_timeout_s must be finite and positive")
        self.interface = str(interface)
        self.domain_id = int(domain_id)
        self.sdk_path = None if sdk_path is None else str(sdk_path)
        self.temperature_limit_c = float(temperature_limit_c)
        self.state_timeout_s = float(state_timeout_s)
        self.read_only = bool(read_only)
        self._state_lock = threading.Condition(threading.RLock())
        self._cmd_lock = threading.Lock()
        self._publisher = None
        self._subscriber = None
        self._message = None
        self._connected = False
        self._closing = False
        self._closed = False
        self._commanded = False
        self._state = None
        self._seq = 0
        self._fault = None
        self.last_command = None

    @property
    def connected(self):
        with self._state_lock:
            return self._connected

    @property
    def fault(self):
        with self._state_lock:
            return self._fault

    @property
    def commanded(self):
        with self._cmd_lock:
            return self._commanded

    def _init_sdk(self):
        global _DDS_FACTORY_KEY
        if self.sdk_path is not None and self.sdk_path not in sys.path:
            sys.path.insert(0, self.sdk_path)
        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, MotorCmd_
        except ImportError as exc:
            raise RuntimeError(
                "unitree_sdk2py is required for Dex5s DDS control; install it or pass sdk_path"
            ) from exc

        key = (self.domain_id, self.interface)
        with _FACTORY_LOCK:
            if _DDS_FACTORY_KEY is None:
                ChannelFactoryInitialize(key[0], key[1])
                _DDS_FACTORY_KEY = key
            elif _DDS_FACTORY_KEY != key:
                raise RuntimeError(
                    f"DDS ChannelFactory already initialized for {_DDS_FACTORY_KEY}; "
                    f"cannot switch to {key}"
                )

        publisher = None
        message = None
        if not self.read_only:
            publisher = ChannelPublisher(COMMAND_TOPIC, HandCmd_)
            message = HandCmd_(
                [MotorCmd_(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0) for _ in range(NUM_JOINTS)],
                [0] * 4,
            )
            publisher.Init()
        subscriber = ChannelSubscriber(STATE_TOPIC, HandState_)
        with self._cmd_lock:
            self._publisher = publisher
            self._message = message
        with self._state_lock:
            self._subscriber = subscriber
        subscriber.Init(self._on_state)
        with self._state_lock:
            self._connected = True

    def connect(self, startup_timeout=5.0):
        if not np.isfinite(startup_timeout) or startup_timeout <= 0:
            raise ValueError("startup_timeout must be finite and positive")
        if self.connected:
            raise RuntimeError("Dex5sDdsHand is already connected")
        with self._cmd_lock:
            self._closing = False
            self._closed = False
            self._commanded = False
        with self._state_lock:
            self._state = None
            self._fault = None
            self._seq = 0
            self.last_command = None
        self._init_sdk()
        deadline = time.monotonic() + startup_timeout
        try:
            with self._state_lock:
                while self._state is None and self._fault is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._state_lock.wait(min(remaining, 0.05))
                if self._fault is not None:
                    raise self._fault
                if self._state is None:
                    fault = HandTimeout(
                        f"No Dex5s state received on {STATE_TOPIC} within {startup_timeout:.2f} s",
                        stamp_mono=time.monotonic(),
                    )
                    self._fault = fault
                    raise fault
        except HandFault:
            self.close()
            raise

    def _parse_state(self, message, stamp, seq):
        try:
            motors = list(message.motor_state)
        except (AttributeError, TypeError) as exc:
            raise HandFault("Malformed Dex5s state payload: missing motor_state") from exc
        if len(motors) != NUM_JOINTS:
            raise HandFault(f"Expected {NUM_JOINTS} Dex5s motors, got {len(motors)}")
        try:
            q_wire = np.asarray([motor.q for motor in motors], dtype=np.float64)
            dq_wire = np.asarray([motor.dq for motor in motors], dtype=np.float64)
            tau_wire = np.asarray([motor.tau_est for motor in motors], dtype=np.float64)
            raw_temperatures = [motor.temperature for motor in motors]
            motorstates = np.asarray([motor.motorstate for motor in motors], dtype=np.int64)
            errors = np.asarray(message.error, dtype=np.int64).ravel()
        except (AttributeError, TypeError, ValueError) as exc:
            raise HandFault(f"Malformed Dex5s state payload: {exc}") from exc
        try:
            temperatures = np.asarray(raw_temperatures, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise HandFault("Dex5s motor temperature feedback is non-finite or malformed") from exc
        if (
            q_wire.shape != (NUM_JOINTS,)
            or dq_wire.shape != (NUM_JOINTS,)
            or tau_wire.shape != (NUM_JOINTS,)
        ):
            raise HandFault("Dex5s motor feedback has an invalid shape")
        if not (
            np.isfinite(q_wire).all()
            and np.isfinite(dq_wire).all()
            and np.isfinite(tau_wire).all()
        ):
            raise HandFault("Dex5s motor feedback contains non-finite values")
        if temperatures.shape != (NUM_JOINTS, 2) or not np.isfinite(temperatures).all():
            raise HandFault("Dex5s motor temperature feedback is non-finite or malformed")
        if motorstates.shape != (NUM_JOINTS,):
            raise HandFault("Dex5s motor state payload has an invalid shape")
        bad = np.flatnonzero(motorstates != 0)
        if bad.size:
            index = int(bad[0])
            raise HandFault(
                f"Dex5s motor {WIRE_JOINT_ORDER[index]} motorstate={int(motorstates[index])}"
            )
        if errors.size == 0:
            raise HandFault("Dex5s hand error payload is empty")
        if np.any(errors != 0):
            raise HandFault(f"Dex5s hand error bits set: {errors.tolist()}")
        max_temperature = float(np.max(temperatures))
        if not max_temperature < self.temperature_limit_c:
            raise HandFault(
                f"Dex5s motor temperature {max_temperature:.1f} C reached limit "
                f"{self.temperature_limit_c:.1f} C"
            )
        return HandState(
            q=wire_to_model(q_wire),
            dq=wire_to_model(dq_wire),
            tau=wire_to_model(tau_wire),
            temperatures_wire=temperatures.copy(),
            max_temperature_c=max_temperature,
            seq=seq,
            stamp_mono=stamp,
        )

    def _on_state(self, message):
        stamp = time.monotonic()
        with self._state_lock:
            if self._fault is not None:
                return
            try:
                state = self._parse_state(message, stamp, self._seq + 1)
            except HandFault as fault:
                if fault.stamp_mono is None:
                    fault.stamp_mono = stamp
                self._fault = fault
                self._state_lock.notify_all()
                return
            except Exception as exc:
                self._fault = HandFault(
                    f"Malformed Dex5s state payload: {exc}", stamp_mono=stamp
                )
                self._state_lock.notify_all()
                return
            self._seq += 1
            self._state = state
            self._state_lock.notify_all()

    def _latch_fault_locked(self, fault):
        if self._fault is None:
            self._fault = fault
            self._state_lock.notify_all()
        return self._fault

    def _require_fresh_state_locked(self):
        if self._fault is not None:
            raise self._fault
        now = time.monotonic()
        state = self._state
        if state is None:
            fault = HandTimeout(f"No Dex5s state received on {STATE_TOPIC}", stamp_mono=now)
            self._latch_fault_locked(fault)
            raise fault
        age = now - state.stamp_mono
        if age > self.state_timeout_s:
            fault = HandTimeout(
                f"Dex5s state age {age:.3f} s exceeds {self.state_timeout_s:.3f} s",
                stamp_mono=now,
            )
            self._latch_fault_locked(fault)
            raise fault

    def read_fresh(self, last_seq=None, timeout=0.2):
        if not np.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and non-negative")
        deadline = time.monotonic() + timeout
        with self._state_lock:
            if not self._connected:
                raise RuntimeError("Dex5sDdsHand is not connected")
            while True:
                if self._fault is not None:
                    raise self._fault
                now = time.monotonic()
                state = self._state
                if state is not None:
                    age = now - state.stamp_mono
                    if age > self.state_timeout_s:
                        fault = HandTimeout(
                            f"Dex5s state age {age:.3f} s exceeds {self.state_timeout_s:.3f} s",
                            stamp_mono=now,
                        )
                        self._latch_fault_locked(fault)
                        raise fault
                    if last_seq is None or state.seq > int(last_seq):
                        return state
                remaining = deadline - now
                if remaining <= 0:
                    if last_seq is not None and state is not None:
                        reason = f"Dex5s state sequence stalled at {state.seq}"
                    else:
                        reason = "Timed out waiting for fresh Dex5s state"
                    fault = HandTimeout(f"{reason} after {timeout:.3f} s", stamp_mono=now)
                    self._latch_fault_locked(fault)
                    raise fault
                self._state_lock.wait(min(remaining, 0.05))

    def send(self, target_model, kp=2.0, kd=0.1):
        target = _vector22(target_model, "target_model")
        kp_wire = model_to_wire(_gain_vector(kp, "kp"))
        kd_wire = model_to_wire(_gain_vector(kd, "kd"))
        with self._cmd_lock:
            if self.read_only:
                raise RuntimeError("Dex5sDdsHand is read-only; command writes are disabled")
            if self._closing or self._closed:
                raise RuntimeError("Dex5sDdsHand is closing or closed")
            publisher = self._publisher
            message = self._message
            if publisher is None or message is None:
                raise RuntimeError("Dex5sDdsHand is not connected")
            with self._state_lock:
                self._require_fresh_state_locked()
            wire_target = model_to_wire(target)
            for index, motor in enumerate(message.motor_cmd):
                motor.mode = 1
                motor.q = float(wire_target[index])
                motor.dq = 0.0
                motor.tau = 0.0
                motor.kp = float(kp_wire[index])
                motor.kd = float(kd_wire[index])
            self._commanded = True
            if not publisher.Write(message):
                fault = HandFault(
                    "Dex5s DDS command write failed", stamp_mono=time.monotonic()
                )
                with self._state_lock:
                    fault = self._latch_fault_locked(fault)
                raise fault
            self.last_command = target.copy()

    def _publish_release_locked(self):
        publisher = self._publisher
        message = self._message
        for motor in message.motor_cmd:
            motor.mode = 0
            motor.q = 0.0
            motor.dq = 0.0
            motor.tau = 0.0
            motor.kp = 0.0
            motor.kd = 0.0
        if not publisher.Write(message):
            raise HandFault("Dex5s DDS release write failed", stamp_mono=time.monotonic())

    def release(self):
        if self.read_only:
            return
        with self._cmd_lock:
            if self._closing or self._closed:
                return
            if self._publisher is None or self._message is None:
                return
            self._publish_release_locked()

    def close(self):
        with self._cmd_lock:
            if self._closed:
                return
            self._closing = True
            publisher = self._publisher
            if not self.read_only and self._commanded:
                try:
                    self._publish_release_locked()
                except HandFault:
                    pass
            self._publisher = None
            self._message = None
            self._closed = True
            with self._state_lock:
                subscriber = self._subscriber
                self._subscriber = None
                self._connected = False
        if publisher is not None:
            publisher.Close()
        if subscriber is not None:
            subscriber.Close()


class TargetGuard:
    """Clip, rate-limit, and validate Dex5s joint targets before sending."""

    def __init__(
        self,
        lower_limits,
        upper_limits,
        max_speed_rad_s=8.0,
        dt=0.02,
        takeover_tolerance_rad=0.15,
    ):
        lower = np.asarray(lower_limits, dtype=np.float64)
        upper = np.asarray(upper_limits, dtype=np.float64)
        if lower.shape != (NUM_JOINTS,) or upper.shape != (NUM_JOINTS,):
            raise ValueError(f"Expected {NUM_JOINTS}-joint lower and upper limits")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()) or np.any(lower >= upper):
            raise ValueError("Joint limits must be finite with lower < upper")
        if not np.isfinite(max_speed_rad_s) or max_speed_rad_s <= 0:
            raise ValueError("max_speed_rad_s must be finite and positive")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not np.isfinite(takeover_tolerance_rad) or takeover_tolerance_rad < 0:
            raise ValueError("takeover_tolerance_rad must be finite and non-negative")
        self.lower_limits = lower
        self.upper_limits = upper
        self.max_speed_rad_s = float(max_speed_rad_s)
        self.dt = float(dt)
        self.takeover_tolerance_rad = float(takeover_tolerance_rad)
        self.max_step_rad = self.max_speed_rad_s * self.dt
        self.last_target = None
        self.limit_clips = 0
        self.rate_limits = 0
        self.interventions = 0

    def check_takeover(self, measured_q):
        measured = _vector22(measured_q, "measured_q")
        within = (measured >= self.lower_limits - self.takeover_tolerance_rad) & (
            measured <= self.upper_limits + self.takeover_tolerance_rad
        )
        if not within.all():
            bad = np.flatnonzero(~within)
            details = ", ".join(
                f"{DEX5S_JOINT_ORDER[int(index)]}={measured[index]:.3f} "
                f"(limits {self.lower_limits[index]:.3f}..{self.upper_limits[index]:.3f})"
                for index in bad
            )
            raise TakeoverFault(
                f"Measured pose outside command limits by more than "
                f"{self.takeover_tolerance_rad:.3f} rad: {details}"
            )
        clipped = np.clip(measured, self.lower_limits, self.upper_limits)
        self.last_target = clipped.copy()
        return clipped

    def apply(
        self,
        target,
        *,
        dt=None,
        max_speed_rad_s=None,
        measured=None,
        max_tracking_lead_rad=None,
    ):
        requested = _vector22(target, "target")
        original = requested.copy()
        limited = np.clip(original, self.lower_limits, self.upper_limits)
        clipped_mask = np.abs(limited - original) > 1e-6
        speed = self.max_speed_rad_s
        if max_speed_rad_s is not None:
            speed = float(max_speed_rad_s)
            if not np.isfinite(speed) or speed <= 0.0:
                raise ValueError("max_speed_rad_s must be finite and positive")
        lead = None
        measured_q = None
        if max_tracking_lead_rad is not None:
            if measured is None:
                raise ValueError(
                    "measured is required when max_tracking_lead_rad is set"
                )
            measured_q = _vector22(measured, "measured")
            lead = np.asarray(max_tracking_lead_rad, dtype=np.float64)
            if lead.ndim == 0:
                lead = np.full(NUM_JOINTS, float(lead), dtype=np.float64)
            if lead.shape != (NUM_JOINTS,):
                raise ValueError(
                    f"max_tracking_lead_rad must be a scalar or length-{NUM_JOINTS} vector"
                )
            if np.isnan(lead).any() or np.any(lead < 0.0):
                raise ValueError(
                    "max_tracking_lead_rad must be non-negative and not NaN"
                )
        elif measured is not None:
            measured_q = _vector22(measured, "measured")

        lo = self.lower_limits.copy()
        hi = self.upper_limits.copy()
        max_step = 0.0
        previous = self.last_target
        if previous is not None:
            step_dt = self.dt if dt is None else max(0.0, min(float(dt), self.dt))
            max_step = speed * step_dt
            lo = np.maximum(lo, previous - max_step)
            hi = np.minimum(hi, previous + max_step)
        if lead is not None:
            active = np.isfinite(lead)
            lo = np.maximum(lo, np.where(active, measured_q - lead, -np.inf))
            hi = np.minimum(hi, np.where(active, measured_q + lead, np.inf))
            conflict = lo > hi + 1e-9
            if conflict.any():
                entries = []
                for index in np.flatnonzero(conflict):
                    joint = int(index)
                    previous_q = (
                        float(measured_q[joint])
                        if previous is None
                        else float(previous[joint])
                    )
                    entries.append(
                        f"{DEX5S_JOINT_ORDER[joint]} "
                        f"lag={abs(previous_q - float(measured_q[joint])):.3f} rad "
                        f"(measured={measured_q[joint]:.3f}, "
                        f"last_target={previous_q:.3f}, "
                        f"lead={lead[joint]:.3f}, max_step={max_step:.3f})"
                    )
                raise HandFault(
                    "Tracking lead guard conflict: " + ", ".join(entries)
                )
        sent = np.clip(original, lo, hi)
        rate_limited = previous is not None and bool(
            np.any(np.abs(limited - previous) > max_step)
        )
        lead_limited = lead is not None and bool(
            np.any(np.abs(sent - limited) > 1e-9)
        )
        self.last_target = sent.copy()
        if clipped_mask.any():
            self.limit_clips += 1
            joints = [DEX5S_JOINT_ORDER[int(i)] for i in np.flatnonzero(clipped_mask)]
            _LOG.debug(
                "TargetGuard limit clip on %s: original=%s sent=%s",
                joints,
                original.tolist(),
                sent.tolist(),
            )
        if rate_limited:
            self.rate_limits += 1
        if clipped_mask.any() or rate_limited or lead_limited:
            self.interventions += 1
        return sent
