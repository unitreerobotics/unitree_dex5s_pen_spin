"""50 Hz real-robot deployment state machine for the Dex5s pen-spin policy."""

from __future__ import annotations

import json
import math
import os
import queue
import select
import signal
import sys
import termios
import threading
import time
import tty
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER

from .action import ResidualActionFilter
from .config import (
    CTRL_DT,
    CTRL_HZ,
    DEX5S_MAX_DROP_BELOW_PALM_M,
    FINGER_ROLL1_JOINTS,
    MAX_TEMPERATURE_LIMIT_C,
    OPEN_SPLAY_POSE_RAD,
    PEN_POS_BOUND_M,
    resolve_motor_gains,
)
from .hand import HandFault, TargetGuard, wire_to_model
from .obs import build_policy_observation
from .pose import AxisSignResolver, PlacementGate, PoseTimeout
from .reference import ClipClock
from .safety import LoopOverrun, SafetyFault, SignalGuard, smoothstep_ramp

_JOINT_COUNT = len(DEX5S_JOINT_ORDER)
_OPEN_SPLAY_TOLERANCE_RAD = 0.15
READY_GUIDANCE_PERIOD_S = 0.5
_START_INPUTS = frozenset(("", "c", "go", "start"))
_CANCEL_INPUTS = frozenset(("q", "quit", "exit"))
_STOP_INPUTS = frozenset(("b", "q", "quit", "exit"))
_NO_CONFIRMATION = object()
_DEFAULT_INPUT = input
_ESC_NORMAL = 0
_ESC_START = 1
_ESC_CSI = 2
_ESC_SS2 = 3
_ESC_SS3 = 4
_ESC_TIMEOUT_S = 0.05


class DeploymentState(str, Enum):
    """States of the deployment state machine."""

    INIT = "INIT"
    RAMP_TO_START = "RAMP_TO_START"
    READY = "READY"
    HOLD = "HOLD"
    TRACK = "TRACK"
    RETURN_NEUTRAL = "RETURN_NEUTRAL"
    ESTOP = "ESTOP"
    DONE = "DONE"


_FRAME_PUB_STATES = frozenset(
    (
        DeploymentState.RAMP_TO_START,
        DeploymentState.READY,
        DeploymentState.HOLD,
        DeploymentState.TRACK,
        DeploymentState.RETURN_NEUTRAL,
        DeploymentState.ESTOP,
        DeploymentState.DONE,
    )
)


@dataclass(frozen=True)
class LoopResult:
    """Summary of one deployment run after shutdown and release."""

    state: DeploymentState
    fault: BaseException | None
    reason: str
    policy_ticks: int


class _StopRequest(Exception):
    """Internal control-flow signal for a graceful operator interrupt."""

    def __init__(self, reason, *, operator=False):
        super().__init__(reason)
        self.reason = reason
        self.operator = operator


class PenDropFault(SafetyFault):
    """Raised when the tracked pen drops below the palm or leaves the workspace."""


class _TerminalKeyReader:
    """Read single keypresses from a terminal in cbreak mode."""

    def __init__(self, fd=None, *, stream=None, monotonic=None):
        self._explicit_fd = fd
        self._stream = sys.stdin if stream is None else stream
        self._monotonic = time.monotonic if monotonic is None else monotonic
        self._fd = fd
        self._saved = None
        self._active = False
        self._buffer = bytearray()
        self._pending_keys = deque()
        self._escape_state = _ESC_NORMAL
        self._esc_started_mono = None

    @property
    def active(self):
        return self._active

    def open(self):
        if self._active:
            return self
        if self._explicit_fd is not None:
            fd = self._explicit_fd
            try:
                is_tty = os.isatty(fd)
            except OSError:
                is_tty = False
        else:
            stream = self._stream
            try:
                is_tty = bool(stream.isatty())
            except (AttributeError, OSError, ValueError):
                is_tty = False
            if is_tty:
                try:
                    fd = int(stream.fileno())
                except (AttributeError, OSError, ValueError):
                    is_tty = False
        if not is_tty:
            return self
        saved = termios.tcgetattr(fd)
        self._fd = fd
        self._saved = saved
        try:
            tty.setcbreak(fd)
        except BaseException:
            self._restore()
            raise
        self._active = True
        return self

    def close(self):
        if not self._active:
            return
        self._active = False
        self._restore()

    def _restore(self):
        saved = self._saved
        self._saved = None
        if saved is None or self._fd is None:
            return
        try:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, saved)
        except (termios.error, OSError):
            pass

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _read_available(self):
        fd = self._fd
        if not self._active or fd is None:
            return False
        try:
            readable, _, _ = select.select([fd], [], [], 0.0)
        except (OSError, ValueError):
            return False
        if not readable:
            return False
        try:
            data = os.read(fd, 64)
        except (OSError, ValueError):
            return False
        if not data:
            return False
        if b"\x03" in data:
            raise KeyboardInterrupt
        self._buffer.extend(data)
        return True

    def drain_start_keys(self):
        """Consume pending input, dropping start keys but preserving stop keys."""
        if not self._active or self._fd is None:
            return
        while self._read_available():
            pass
        while True:
            key = self._next_key()
            if key is None:
                break
            if key == "b":
                self._pending_keys.append(key)

    def _next_key(self):
        buffer = self._buffer
        index = 0
        state = self._escape_state
        now = self._monotonic()
        while index < len(buffer):
            byte = buffer[index]
            index += 1
            if state == _ESC_START:
                expired = (
                    self._esc_started_mono is not None
                    and now - self._esc_started_mono > _ESC_TIMEOUT_S
                )
                if byte == 0x5B:
                    state = _ESC_CSI
                    self._esc_started_mono = None
                    continue
                if byte == 0x4F:
                    state = _ESC_SS3
                    self._esc_started_mono = None
                    continue
                if byte == 0x4E and not expired:
                    state = _ESC_SS2
                    self._esc_started_mono = None
                    continue
                if byte == 0x1B:
                    self._esc_started_mono = now
                    continue
                state = _ESC_NORMAL
                self._esc_started_mono = None
                if not expired:
                    continue
            if state == _ESC_CSI:
                if 0x20 <= byte <= 0x3F:
                    continue
                if byte == 0x1B:
                    state = _ESC_START
                    self._esc_started_mono = now
                else:
                    state = _ESC_NORMAL
                continue
            if state in (_ESC_SS2, _ESC_SS3):
                state = _ESC_NORMAL
                continue
            if byte == 0x1B:
                state = _ESC_START
                self._esc_started_mono = now
                continue
            char = chr(byte)
            if char in ("b", "B", "q", "Q"):
                del buffer[:index]
                self._escape_state = state
                self._esc_started_mono = None
                return "b"
            if char in ("c", "C", "\r", "\n"):
                del buffer[:index]
                self._escape_state = state
                self._esc_started_mono = None
                return "c"
        del buffer[:index]
        self._escape_state = state
        return None

    def poll(self):
        if not self._active or self._fd is None:
            return None
        if self._pending_keys:
            return self._pending_keys.popleft()
        if not self._buffer and not self._read_available():
            return None
        return self._next_key()


class _NonTtyLineReader:
    """Poll complete lines from non-TTY stdin without blocking the control loop."""

    def __init__(self, stream=None):
        self._stream = sys.stdin if stream is None else stream
        self._fd = None
        self._buffer = ""
        self._lines = []
        self._eof = False
        try:
            fd = int(self._stream.fileno())
        except (AttributeError, OSError, ValueError):
            fd = None
        if fd is not None:
            try:
                select.select([fd], [], [], 0.0)
            except (OSError, ValueError):
                fd = None
        self._fd = fd

    @property
    def eof(self):
        return self._eof

    def _read_chunk(self):
        if self._fd is not None:
            if self._eof:
                return ""
            try:
                readable, _, _ = select.select([self._fd], [], [], 0.0)
            except (OSError, ValueError):
                self._eof = True
                return ""
            if not readable:
                return ""
            try:
                data = os.read(self._fd, 64)
            except (BlockingIOError, OSError, ValueError):
                return ""
            if not data:
                self._eof = True
                return ""
            return data.decode("utf-8", errors="ignore")
        try:
            data = self._stream.read()
        except (AttributeError, OSError, ValueError):
            return ""
        if not data:
            return ""
        return str(data)

    def poll(self):
        if not self._lines:
            chunk = self._read_chunk()
            if chunk:
                self._buffer += chunk
                while "\n" in self._buffer:
                    line, self._buffer = self._buffer.split("\n", 1)
                    self._lines.append(line)
            elif self._buffer and (self._fd is None or self._eof):
                self._lines.append(self._buffer)
                self._buffer = ""
        if self._lines:
            return self._lines.pop(0)
        return None


class DeploymentLoop:
    """Run the 50 Hz policy with ramps, hold, tracking, and safe shutdown."""

    def __init__(
        self,
        config,
        reference,
        command_limits,
        policy,
        hand,
        pose,
        *,
        input_fn=input,
        key_poller=None,
        output=None,
        monotonic=time.monotonic,
        wall_time=time.time,
        sleep=time.sleep,
        signal_guard=None,
        action_filter=None,
        target_guard=None,
        placement_gate=None,
        axis_resolver=None,
        status_period_s=1.0,
    ):
        self.config = config
        self.reference = reference
        limits = np.asarray(command_limits, dtype=np.float64)
        if (
            limits.shape != (_JOINT_COUNT, 2)
            or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1])
        ):
            raise ValueError(
                f"command_limits must be finite ({_JOINT_COUNT}, 2) with lower < upper"
            )
        self.command_limits = limits
        self._kp_vec, self._kd_vec = resolve_motor_gains(
            config.kp,
            config.kd,
            config.large_kp,
            config.large_kd,
            config.roll1_kp,
            config.roll1_kd,
        )
        self._per_joint_gains = (
            config.large_kp is not None
            or config.large_kd is not None
            or config.roll1_kp is not None
            or config.roll1_kd is not None
        )
        self.policy = policy
        self.hand = hand
        self.pose = pose
        self.input_fn = input_fn
        self.key_poller = key_poller
        self._key_reader = None
        self.output = sys.stdout if output is None else output
        self._monotonic = monotonic
        self._wall_time = wall_time
        self._sleep = sleep
        self.signal_guard = SignalGuard() if signal_guard is None else signal_guard
        self.action_filter = (
            ResidualActionFilter() if action_filter is None else action_filter
        )
        self.target_guard = (
            TargetGuard(
                limits[:, 0],
                limits[:, 1],
                max_speed_rad_s=config.max_target_speed_rad_s,
                dt=CTRL_DT,
                takeover_tolerance_rad=config.takeover_tolerance_rad,
            )
            if target_guard is None
            else target_guard
        )
        self.placement_gate = (
            PlacementGate(
                config.placement_max_pos_m,
                config.placement_max_shaft_deg,
            )
            if placement_gate is None
            else placement_gate
        )
        self.axis_resolver = (
            AxisSignResolver() if axis_resolver is None else axis_resolver
        )
        self.status_period_s = float(status_period_s)
        if not np.isfinite(self.status_period_s) or self.status_period_s <= 0:
            raise ValueError("status_period_s must be finite and positive")
        neutral = np.asarray(config.neutral_pose_rad, dtype=np.float64)
        if neutral.shape != (_JOINT_COUNT,) or not np.isfinite(neutral).all():
            raise ValueError(f"neutral_pose_rad must be a finite {_JOINT_COUNT}-vector")
        self._neutral_target = np.clip(
            neutral, self.command_limits[:, 0], self.command_limits[:, 1]
        )
        if (
            not math.isfinite(config.temperature_limit_c)
            or not 0.0 < config.temperature_limit_c <= MAX_TEMPERATURE_LIMIT_C
        ):
            raise ValueError(
                f"temperature_limit_c must be finite and in "
                f"(0, {MAX_TEMPERATURE_LIMIT_C:.1f}]"
            )
        if not np.isfinite(config.hold_s) or config.hold_s <= 0.0:
            raise ValueError("hold_s must be finite and positive")
        if not np.isfinite(config.hold_ramp_s) or config.hold_ramp_s < 0.0:
            raise ValueError("hold_ramp_s must be finite and non-negative")
        if (
            not np.isfinite(config.hold_max_speed_rad_s)
            or config.hold_max_speed_rad_s <= 0.0
        ):
            raise ValueError("hold_max_speed_rad_s must be finite and positive")
        if config.max_tracking_lead_rad is not None and (
            not np.isfinite(config.max_tracking_lead_rad)
            or config.max_tracking_lead_rad < 0.0
        ):
            raise ValueError("max_tracking_lead_rad must be finite and non-negative")
        self.clock = ClipClock(
            len(reference.joint_pos),
            max(1, int(round(config.hold_s * CTRL_HZ))),
        )
        self._roll1_indices = np.array(
            [
                index
                for index, name in enumerate(DEX5S_JOINT_ORDER)
                if name in FINGER_ROLL1_JOINTS
            ],
            dtype=np.intp,
        )
        lead = config.max_tracking_lead_rad
        if lead is not None and lead > 0.0:
            self._tracking_lead_rad = np.full(
                _JOINT_COUNT, np.inf, dtype=np.float64
            )
            self._tracking_lead_rad[self._roll1_indices] = lead
        else:
            self._tracking_lead_rad = None
        self._telemetry = None
        self._startup_start = None
        self._last_pose_sample = None
        self.state = DeploymentState.INIT
        self.fault = None
        self.reason = ""
        self.policy_ticks = 0
        self._last_raw_action = np.zeros(_JOINT_COUNT, dtype=np.float32)
        self._last_q = None
        self._last_state_seq = None
        self._deadline = None
        self._last_send_time = None
        self._last_status_time = None
        self._last_ready_log_time = None
        self._inline_status_active = False
        self._hand_connected = False
        self._initial_q = None
        self._placement = None
        self._armed = False
        self._motors_commanded = False
        self._frame_socket = None
        self._frame_zmq = None
        self._confirm_queue = None
        self._confirm_stop = None
        self._confirm_request = None
        self._confirm_thread = None

    @property
    def last_measured_q(self):
        return None if self._last_q is None else self._last_q.copy()

    def run(self):
        """Execute INIT through shutdown and always release and close the hand."""
        self.state = DeploymentState.INIT
        self.fault = None
        self.reason = ""
        self.policy_ticks = 0
        self.clock.reset()
        self.action_filter.reset()
        self.axis_resolver.reset()
        self._last_raw_action = np.zeros(_JOINT_COUNT, dtype=np.float32)
        self._last_q = None
        self._last_state_seq = None
        self._deadline = None
        self._last_send_time = None
        self._last_status_time = None
        self._last_ready_log_time = None
        self._inline_status_active = False
        self._hand_connected = False
        self._initial_q = None
        self._placement = None
        self._armed = False
        self._motors_commanded = False
        self._confirm_queue = None
        self._confirm_stop = None
        self._confirm_request = None
        self._confirm_thread = None
        self._key_reader = None
        self._line_reader = None
        self._startup_start = self._monotonic()
        self._last_pose_sample = None
        self._telemetry = (
            {
                "t_mono": [],
                "state": [],
                "frame": [],
                "q": [],
                "dq": [],
                "tau": [],
                "target": [],
                "raw_action": [],
                "pen_pose": [],
                "pose_age_s": [],
                "max_temp_c": [],
                "state_seq": [],
                "raw_pen_pose": [],
                "pose_mode": [],
                "pose_directed": [],
                "temperatures_max_per_motor": [],
            }
            if self.config.log_path is not None
            else None
        )

        reader = None
        line_reader = None
        if self.key_poller is None and self.input_fn is _DEFAULT_INPUT:
            candidate = _TerminalKeyReader(monotonic=self._monotonic)
            candidate.open()
            if candidate.active:
                reader = candidate
            else:
                line_reader = _NonTtyLineReader()
        self._key_reader = reader
        self._line_reader = line_reader

        fault = None
        return_neutral = bool(self.config.return_to_neutral)
        try:
            with self.signal_guard:
                try:
                    try:
                        start_state = self._preflight()
                        self._check_signal()
                        self._set_state(DeploymentState.RAMP_TO_START)
                        self._start_ramp(start_state)
                        self._run_ready_and_policy()
                        self._set_state(
                            DeploymentState.RETURN_NEUTRAL
                            if return_neutral
                            else DeploymentState.DONE
                        )
                        self.reason = "clip complete"
                    except _StopRequest as stop:
                        if return_neutral:
                            self._set_state(
                                DeploymentState.RETURN_NEUTRAL
                                if stop.operator
                                else DeploymentState.ESTOP
                            )
                        else:
                            self._set_state(
                                DeploymentState.DONE
                                if stop.operator
                                else DeploymentState.ESTOP
                            )
                        self.reason = stop.reason
                        self._log(f"stop: {self.reason}")
                    except SafetyFault as exc:
                        self._set_state(DeploymentState.ESTOP)
                        fault = exc
                        self.fault = exc
                        self.reason = f"{type(exc).__name__}: {exc}"
                        self._log(f"fault: {self.reason}")
                    except Exception as exc:
                        self._set_state(DeploymentState.ESTOP)
                        self.fault = exc
                        raise

                    if self._armed and return_neutral:
                        immediate = (
                            isinstance(fault, (HandFault, PenDropFault))
                            or self.signal_guard.immediate
                        )
                        try:
                            self._neutral_ramp(immediate=immediate)
                        except SafetyFault as exc:
                            self._set_state(DeploymentState.ESTOP)
                            if fault is None:
                                fault = exc
                                self.fault = exc
                            self.reason = (
                                f"{self.reason}; shutdown: {type(exc).__name__}: {exc}"
                            )
                            self._log(f"shutdown fault: {type(exc).__name__}: {exc}")
                    if (
                        return_neutral
                        and self.state is DeploymentState.RETURN_NEUTRAL
                    ):
                        self._set_state(DeploymentState.DONE)
                    if self.state in (DeploymentState.DONE, DeploymentState.ESTOP):
                        self._publish_frame(self.clock.frame)
                    return LoopResult(
                        state=self.state,
                        fault=fault,
                        reason=self.reason,
                        policy_ticks=self.policy_ticks,
                    )
                finally:
                    try:
                        self._cleanup()
                    finally:
                        try:
                            self._close_frame_publisher()
                        finally:
                            self._save_telemetry()
        finally:
            if self._inline_status_active:
                self.output.write("\n")
                self.output.flush()
                self._inline_status_active = False
            if self._key_reader is not None:
                self._key_reader.close()
                self._key_reader = None

    def _set_state(self, state):
        if state is not self.state:
            self._log(f"state {self.state.value} -> {state.value}")
            self.state = state

    def _log(self, message):
        if self._inline_status_active:
            self.output.write("\n")
            self._inline_status_active = False
        print(message, file=self.output, flush=True)

    def _startup_log(self, message):
        elapsed_ms = (self._monotonic() - self._startup_start) * 1000.0
        self._log(f"startup: +{elapsed_ms:.0f} ms {message}")

    def _cleanup(self):
        self._stop_confirm_reader()
        try:
            if self._armed or self._motors_commanded:
                self.hand.release()
        finally:
            try:
                self.hand.close()
            finally:
                self.pose.close()

    def _open_frame_publisher(self):
        endpoint = self.config.frame_endpoint
        if endpoint is None:
            return
        import zmq

        socket = zmq.Context.instance().socket(zmq.PUB)
        socket.setsockopt(zmq.SNDHWM, 2)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.bind(endpoint)
        except BaseException:
            socket.close(linger=0)
            raise
        self._frame_socket = socket
        self._frame_zmq = zmq

    def _close_frame_publisher(self):
        socket = self._frame_socket
        self._frame_socket = None
        self._frame_zmq = None
        if socket is not None:
            socket.close(linger=0)

    def _publish_frame(self, frame):
        socket = self._frame_socket
        if socket is None or self.state not in _FRAME_PUB_STATES:
            return
        message = {
            "clip": self.reference.clip_id,
            "phase": self.state.value,
            "frame": int(frame),
            "timestamp": float(self._wall_time()),
        }
        q = self._last_q
        if (
            q is not None
            and q.shape == (_JOINT_COUNT,)
            and np.isfinite(q).all()
        ):
            message["q"] = [float(value) for value in q]
        payload = json.dumps(message, separators=(",", ":"))
        try:
            socket.send_string(payload, flags=self._frame_zmq.NOBLOCK)
        except self._frame_zmq.Again:
            pass

    def _signal_reason(self):
        signum = self.signal_guard.last_signal
        if signum is None:
            return "operator interrupt"
        try:
            return f"signal {signal.Signals(signum).name}"
        except ValueError:
            return f"signal {signum}"

    def _check_signal(self):
        if self.signal_guard.requested:
            raise _StopRequest(self._signal_reason())

    def _single_key_mode(self):
        return self.key_poller is not None or self._key_reader is not None

    def _normalize_key(self, raw):
        if raw is None:
            return None
        if raw in ("\r", "\n"):
            return "c"
        text = str(raw).strip().lower()
        if text in ("b", "q", "quit", "exit"):
            return "b"
        if text in ("c", "go", "start"):
            return "c"
        return None

    def _poll_key(self):
        if self.key_poller is not None:
            raw = self.key_poller()
        elif self._key_reader is not None:
            raw = self._key_reader.poll()
        else:
            raw = None
        return self._normalize_key(raw)

    def _poll_stop_input(self):
        if self._line_reader is None:
            return None
        line = self._line_reader.poll()
        if line is None:
            return None
        if line.strip().lower() in _STOP_INPUTS:
            return "b"
        return None

    def _check_ramp_stop(self):
        if self._poll_key() == "b":
            raise _StopRequest("operator stop ('b')", operator=True)

    def _check_operator_stop(self):
        key = self._poll_key()
        if key == "b":
            raise _StopRequest("operator stop ('b')", operator=True)
        if self._line_reader is not None and (
            self.state in (DeploymentState.HOLD, DeploymentState.TRACK)
            or (
                self.state is DeploymentState.READY
                and not self.config.wait_for_confirmation
            )
        ):
            if self._poll_stop_input() == "b":
                raise _StopRequest("operator stop ('b')", operator=True)
        return key

    def _read_state(self, *, initial=False):
        last_seq = None if initial else self._last_state_seq
        state = self.hand.read_fresh(
            last_seq=last_seq, timeout=self.config.state_timeout_s
        )
        q = np.asarray(state.q, dtype=np.float64)
        if q.shape != (_JOINT_COUNT,) or not np.isfinite(q).all():
            raise HandFault(f"Dex5s state q must be a finite {_JOINT_COUNT}-vector")
        if state.max_temperature_c >= self.config.temperature_limit_c:
            raise HandFault(
                f"Dex5s motor temperature {state.max_temperature_c:.1f} C reached limit "
                f"{self.config.temperature_limit_c:.1f} C",
                stamp_mono=state.stamp_mono,
            )
        self._last_state_seq = state.seq
        self._last_q = q.copy()
        return state

    def _poll_pose(self, reference_axis):
        sample = self.pose.poll(now=self._wall_time(), mono=self._monotonic())
        resolved = self.axis_resolver.resolve_sample(
            sample, reference_axis=reference_axis, stamp=sample.received
        )
        self._last_pose_sample = sample
        return resolved

    def _check_pose_fresh(self, resolved, now):
        age = max(
            self._wall_time() - resolved.timestamp,
            now - resolved.received,
        )
        if age > self.config.pose_max_age_s:
            raise PoseTimeout(
                f"No fresh FP5D pose within {self.config.pose_max_age_s:.2f} s"
            )

    def _poll_ready_pose(self):
        reference_axis = self.reference.pen_features[0, 3:6]
        try:
            sample = self.pose.poll(
                now=self._wall_time(), mono=self._monotonic(), latch_timeout=False
            )
        except PoseTimeout as exc:
            self._last_ready_pose_error = str(exc)
            self._last_pose_sample = None
            return None
        self.axis_resolver.reset()
        resolved = self.axis_resolver.resolve_sample(
            sample, reference_axis=reference_axis, stamp=sample.received
        )
        now = self._monotonic()
        age = max(
            self._wall_time() - resolved.timestamp,
            now - resolved.received,
        )
        if age > self.config.pose_max_age_s:
            self._last_ready_pose_error = (
                f"FP5D pose stale ({age * 1000.0:.0f} ms > "
                f"{self.config.pose_max_age_s * 1000.0:.0f} ms)"
            )
            self._last_pose_sample = None
            return None
        self._last_ready_pose_error = None
        self._last_pose_sample = sample
        return resolved

    def _required_ticks(self, delta):
        if delta <= 0.0:
            return 0
        return math.ceil(
            1.5 * delta / (self.config.max_target_speed_rad_s * CTRL_DT)
        )

    def _start_ramp_endpoints(self):
        open_pose = np.clip(
            np.asarray(OPEN_SPLAY_POSE_RAD, dtype=np.float64),
            self.command_limits[:, 0],
            self.command_limits[:, 1],
        )
        end = np.clip(
            np.asarray(self.reference.joint_pos[0], dtype=np.float64),
            self.command_limits[:, 0],
            self.command_limits[:, 1],
        )
        return open_pose, end

    def _needs_open_splay(self, open_pose, end):
        initial = self._initial_q
        return (
            float(np.max(np.abs(initial - open_pose))) > _OPEN_SPLAY_TOLERANCE_RAD
            and float(np.max(np.abs(initial))) > _OPEN_SPLAY_TOLERANCE_RAD
            and float(np.max(np.abs(initial - end))) > _OPEN_SPLAY_TOLERANCE_RAD
        )

    def _check_move_duration(self):
        if self._initial_q is None:
            raise RuntimeError("Start ramp requires a measured takeover pose")
        open_pose, end = self._start_ramp_endpoints()
        move_seconds = self.config.move_ease_s
        delta_to_open = float(np.max(np.abs(self._initial_q - open_pose)))
        if self._needs_open_splay(open_pose, end):
            delta_end = float(np.max(np.abs(end - open_pose)))
            max_delta = max(delta_to_open, delta_end)
            required = (
                self._required_ticks(delta_to_open)
                + self._required_ticks(delta_end)
            ) * CTRL_DT
        else:
            max_delta = float(np.max(np.abs(end - self._initial_q)))
            required = self._required_ticks(max_delta) * CTRL_DT
        if (
            not math.isfinite(move_seconds)
            or move_seconds <= 0.0
            or (max_delta > 0.0 and move_seconds < required)
        ):
            raise ValueError(
                f"--move-seconds {move_seconds:.3f} is too short for "
                f"max_target_speed_rad_s {self.config.max_target_speed_rad_s:.1f}; "
                f"max joint delta {max_delta:.3f} rad requires at least "
                f"{required:.3f} s"
            )

    def _preflight(self):
        self._open_frame_publisher()
        self._startup_log(
            f"connecting DDS interface={self.config.dds_interface} "
            f"domain={self.config.domain_id}"
        )
        self.hand.connect(startup_timeout=self.config.startup_timeout_s)
        self._hand_connected = True
        state = self._read_state(initial=True)
        self._initial_q = self.target_guard.check_takeover(state.q)
        self._startup_log(
            f"hand ready: {_JOINT_COUNT} motors max_temp={state.max_temperature_c:.1f}C "
            f"seq={state.seq}"
        )
        self._startup_log(f"connecting pose stream {self.config.pose_endpoint}")
        self.pose.connect()
        self._check_move_duration()
        self._log(
            f"preflight: clip={self.reference.clip_id} "
            f"frames={len(self.reference.joint_pos)} hold_ticks={self.clock.hold_ticks} "
            f"kp={self.config.kp:.3f} kd={self.config.kd:.3f} "
            f"start_max={float(np.max(np.abs(self._initial_q))):.3f} rad"
        )
        self._check_signal()
        return state

    def _release_requested(self, *, stop_on_request):
        if stop_on_request:
            return self.signal_guard.requested
        return self.signal_guard.immediate

    def _send_command(
        self,
        target,
        *,
        resolved=None,
        stop_on_request=True,
        arm=False,
        max_speed_rad_s=None,
        measured=None,
        max_tracking_lead_rad=None,
        abort_on_tracking_lead=False,
    ):
        if self._release_requested(stop_on_request=stop_on_request):
            raise _StopRequest(self._signal_reason())
        now = self._monotonic()
        lateness = now - self._deadline
        if lateness > self.config.max_loop_overrun_s:
            raise LoopOverrun(
                f"Control loop missed its {CTRL_DT:.2f} s deadline by {lateness:.3f} s"
            )
        if resolved is not None:
            self._check_pose_fresh(resolved, now)
        elapsed = None if self._last_send_time is None else now - self._last_send_time
        sent = self.target_guard.apply(
            target,
            dt=elapsed,
            max_speed_rad_s=max_speed_rad_s,
            measured=measured,
            max_tracking_lead_rad=max_tracking_lead_rad,
        )
        if self._release_requested(stop_on_request=stop_on_request):
            raise _StopRequest(self._signal_reason())
        if abort_on_tracking_lead and max_tracking_lead_rad is not None:
            self._check_tracking_lead_abort(
                target, measured, max_tracking_lead_rad
            )
        pre_send = self._monotonic()
        lateness = pre_send - self._deadline
        if lateness > self.config.max_loop_overrun_s:
            raise LoopOverrun(
                f"Control loop missed its {CTRL_DT:.2f} s deadline by {lateness:.3f} s"
            )
        if resolved is not None:
            self._check_pose_fresh(resolved, pre_send)
        try:
            if self._per_joint_gains:
                self.hand.send(sent, kp=self._kp_vec, kd=self._kd_vec)
            else:
                self.hand.send(sent, kp=self.config.kp, kd=self.config.kd)
        except BaseException:
            if getattr(self.hand, "commanded", False):
                self._motors_commanded = True
                if arm:
                    self._armed = True
            raise
        self._motors_commanded = True
        if arm:
            self._armed = True
        after = self._monotonic()
        self._last_send_time = after
        lateness = after - self._deadline
        if lateness > self.config.max_loop_overrun_s:
            raise LoopOverrun(
                f"Control loop missed its {CTRL_DT:.2f} s deadline by {lateness:.3f} s"
            )
        return sent

    def _check_tracking_lead_abort(self, target, measured, lead):
        lead_vec = np.asarray(lead, dtype=np.float64)
        requested = np.clip(
            np.asarray(target, dtype=np.float64),
            self.target_guard.lower_limits,
            self.target_guard.upper_limits,
        )
        measured_q = np.asarray(measured, dtype=np.float64)
        delta = np.abs(requested - measured_q)
        violations = np.flatnonzero(
            np.isfinite(lead_vec) & (delta > lead_vec + 1e-9)
        )
        if not violations.size:
            return
        details = ", ".join(
            f"{DEX5S_JOINT_ORDER[int(index)]} lag={delta[index]:.3f} rad "
            f"(measured={measured_q[index]:.3f}, requested={requested[index]:.3f}, "
            f"lead={lead_vec[index]:.3f})"
            for index in violations
        )
        raise HandFault(f"Tracking lead guard conflict: {details}")

    def _start_ramp_samples(self):
        open_pose, end = self._start_ramp_endpoints()
        if not self._needs_open_splay(open_pose, end):
            return smoothstep_ramp(
                self._initial_q, end, self.config.move_ease_s, CTRL_HZ
            )
        delta_open = float(np.max(np.abs(self._initial_q - open_pose)))
        delta_end = float(np.max(np.abs(end - open_pose)))
        total_ticks = max(1, int(round(self.config.move_ease_s * CTRL_HZ)))
        required_open = self._required_ticks(delta_open)
        required_end = self._required_ticks(delta_end)
        proportional = int(round(total_ticks * delta_open / (delta_open + delta_end)))
        stage1_ticks = max(
            required_open,
            min(total_ticks - required_end, proportional),
        )
        stage2_ticks = total_ticks - stage1_ticks

        def samples():
            yield from smoothstep_ramp(
                self._initial_q, open_pose, stage1_ticks / CTRL_HZ, CTRL_HZ
            )
            if stage2_ticks > 0:
                tail = smoothstep_ramp(
                    open_pose, end, stage2_ticks / CTRL_HZ, CTRL_HZ
                )
                next(tail)
                yield from tail

        return samples()

    def _start_ramp(self, state):
        if self._initial_q is None:
            raise RuntimeError("Start ramp requires a measured takeover pose")
        self._startup_log(
            f"starting ramp to frame 0 over {self.config.move_ease_s:.2f} s"
        )
        self._deadline = self._monotonic()
        for index, sample in enumerate(self._start_ramp_samples()):
            self._check_signal()
            self._check_ramp_stop()
            if index == 0:
                self._last_q = np.asarray(state.q, dtype=np.float64)
                self._last_state_seq = state.seq
            else:
                state = self._read_state()
            sent = self._send_command(
                sample,
                arm=index == 0,
                measured=state.q,
                max_tracking_lead_rad=self._tracking_lead_rad,
                abort_on_tracking_lead=True,
            )
            self._record_telemetry(
                0,
                state,
                None,
                sent,
                np.zeros(_JOINT_COUNT, dtype=np.float32),
            )
            self._publish_frame(0)
            self._finish_tick()
        self._check_signal()
        self._startup_log("ramp to frame 0 complete")

    def _start_confirm_reader(self):
        confirm_queue = queue.Queue()
        stop = threading.Event()
        request = threading.Event()
        input_fn = self.input_fn
        self._confirm_queue = confirm_queue
        self._confirm_stop = stop
        self._confirm_request = request

        def reader():
            while not stop.is_set():
                if not request.wait(0.05):
                    continue
                if stop.is_set():
                    return
                request.clear()
                try:
                    line = input_fn("")
                except EOFError:
                    line = "q"
                except BaseException as exc:
                    confirm_queue.put(exc)
                    return
                confirm_queue.put(line)

        self._confirm_thread = threading.Thread(target=reader, daemon=True)
        self._confirm_thread.start()
        request.set()

    def _stop_confirm_reader(self):
        if self._confirm_stop is not None:
            self._confirm_stop.set()
        if self._confirm_request is not None:
            self._confirm_request.set()

    def _request_confirmation(self):
        if self._confirm_request is not None:
            self._confirm_request.set()

    def _take_confirmation(self):
        if self._confirm_queue is None:
            return _NO_CONFIRMATION
        try:
            return self._confirm_queue.get_nowait()
        except queue.Empty:
            return _NO_CONFIRMATION

    def _handle_confirmation(self, item, resolved, placement):
        if isinstance(item, BaseException):
            raise item
        text = "" if item is None else str(item).strip().lower()
        if text == "b":
            raise _StopRequest("operator stop ('b')", operator=True)
        if text in _CANCEL_INPUTS:
            raise _StopRequest("operator cancel", operator=True)
        if text in _START_INPUTS:
            if resolved is not None and placement is not None and placement.passed:
                return True
            if placement is not None:
                self._log(
                    f"{placement.message} Adjust pen and press Enter/'c' again, "
                    "or 'q'/Ctrl+C to release"
                )
            else:
                self._log(
                    "ready: waiting for a fresh FP5D pen pose. Adjust pen and press "
                    "Enter/'c' again, or 'q'/Ctrl+C to release"
                )
            self._request_confirmation()
            return False
        self._log(
            f"ready: unrecognized input {text!r} - press Enter or 'c'+Enter to start, "
            "'q'+Enter or Ctrl+C to release"
        )
        self._request_confirmation()
        return False

    def _confirm_start_key(self, resolved, placement):
        if resolved is not None and placement is not None and placement.passed:
            return True
        if placement is not None:
            self._log(
                f"{placement.message} Adjust pen and press 'c' or Enter again, "
                "or 'b' to stop"
            )
        else:
            self._log(
                "ready: waiting for a fresh FP5D pen pose. "
                "Adjust pen and press 'c' or Enter again, or 'b' to stop"
            )
        return False

    def _output_is_tty(self):
        try:
            return bool(self.output.isatty())
        except (AttributeError, OSError, ValueError):
            return False

    def _emit_ready_guidance(self, resolved, placement):
        now = self._monotonic()
        if (
            self._last_ready_log_time is not None
            and now - self._last_ready_log_time < READY_GUIDANCE_PERIOD_S
        ):
            return
        self._last_ready_log_time = now
        if resolved is None or placement is None:
            detail = getattr(self, "_last_ready_pose_error", None)
            if detail and "ms" in detail:
                message = f"ready: waiting for FP5D pen pose... ({detail})"
            else:
                message = "ready: waiting for FP5D pen pose..."
        else:
            pos_mm = placement.position_error_m * 1000.0
            angle_deg = placement.shaft_angle_deg
            if placement.passed:
                if self._single_key_mode():
                    message = (
                        f"ready: pen dist={pos_mm:.0f}mm angle={angle_deg:.1f}deg (OK) - "
                        "press 'c' or Enter to start, 'b' to stop"
                    )
                else:
                    message = (
                        f"ready: pen dist={pos_mm:.0f}mm angle={angle_deg:.1f}deg (OK) - "
                        "press Enter or 'c'+Enter to start, 'q'+Enter or Ctrl+C to release"
                    )
            else:
                pos_limit_mm = self.placement_gate.max_pos_m * 1000.0
                shaft_limit_deg = self.placement_gate.max_shaft_deg
                message = (
                    f"ready: pen dist={pos_mm:.0f}mm angle={angle_deg:.1f}deg "
                    f"(limit {pos_limit_mm:.0f}mm position, {shaft_limit_deg:.0f}deg shaft) "
                    "- adjust pen..."
                )
        if self._output_is_tty():
            self.output.write(f"\r\x1b[2K{message}")
            self.output.flush()
            self._inline_status_active = True
        else:
            self._log(message)

    def _run_ready_and_policy(self):
        if self._key_reader is not None:
            self._key_reader.drain_start_keys()
        self._set_state(DeploymentState.READY)
        self.axis_resolver.reset()
        self._last_ready_log_time = None
        single_key = self._single_key_mode()
        if self.config.wait_for_confirmation:
            if single_key:
                self._log(
                    "ready: holding clip frame 0; place and align the pen, then "
                    "press 'c' or Enter to start, 'b' to stop"
                )
            else:
                self._log(
                    "ready: holding clip frame 0; place and align the pen, then "
                    "Press Enter or 'c'+Enter to start, 'q'+Enter or Ctrl+C to release"
                )
                if self._line_reader is None:
                    self._start_confirm_reader()
        else:
            ready_deadline = self._monotonic() + self.config.startup_timeout_s
        frame0 = np.clip(
            np.asarray(self.reference.joint_pos[0], dtype=np.float64),
            self.command_limits[:, 0],
            self.command_limits[:, 1],
        )
        try:
            while True:
                self._check_signal()
                key = self._check_operator_stop()
                resolved = self._poll_ready_pose()
                state = self._read_state()
                placement = None
                if resolved is not None:
                    placement = self.placement_gate.check(
                        resolved, self.reference.object_pose[0]
                    )
                    self._placement = placement
                confirmed = False
                if self.config.wait_for_confirmation:
                    if single_key:
                        if key == "c":
                            confirmed = self._confirm_start_key(resolved, placement)
                    elif self._line_reader is not None:
                        item = self._line_reader.poll()
                        if item is not None:
                            confirmed = self._handle_confirmation(
                                item, resolved, placement
                            )
                        elif self._line_reader.eof:
                            confirmed = self._handle_confirmation(
                                "q", resolved, placement
                            )
                    else:
                        item = self._take_confirmation()
                        if item is not _NO_CONFIRMATION:
                            confirmed = self._handle_confirmation(
                                item, resolved, placement
                            )
                elif resolved is not None and placement.passed:
                    confirmed = True
                elif self._monotonic() >= ready_deadline:
                    if resolved is not None and placement is not None:
                        raise SafetyFault(placement.message)
                    raise PoseTimeout(
                        f"No fresh FP5D pose within "
                        f"{self.config.startup_timeout_s:.2f} s"
                    )
                if confirmed:
                    self._log(placement.message)
                    self._stop_confirm_reader()
                    self._set_state(DeploymentState.HOLD)
                    self._policy_tick(
                        state=state,
                        resolved=resolved,
                        raw_sample=self._last_pose_sample,
                    )
                    self._finish_tick()
                    self._run_policy_loop()
                    return
                sent = self._send_command(
                    frame0,
                    measured=state.q,
                    max_tracking_lead_rad=self._tracking_lead_rad,
                    abort_on_tracking_lead=True,
                )
                self._record_telemetry(
                    0,
                    state,
                    resolved,
                    sent,
                    np.zeros(_JOINT_COUNT, dtype=np.float32),
                    raw_sample=self._last_pose_sample
                    if resolved is not None
                    else None,
                )
                self._publish_frame(0)
                self._emit_ready_guidance(resolved, placement)
                self._finish_tick()
        finally:
            self._stop_confirm_reader()

    def _run_policy_loop(self):
        while True:
            self._check_signal()
            self._check_operator_stop()
            if (
                self.state is DeploymentState.HOLD
                and self.clock.tick >= self.clock.hold_ticks
            ):
                self._set_state(DeploymentState.TRACK)
            self._policy_tick()
            self._finish_tick()
            if self.clock.done:
                self._check_signal()
                return

    def _policy_tick(self, *, state=None, resolved=None, raw_sample=None):
        frame = self.clock.frame
        if resolved is None:
            resolved = self._poll_pose(self.reference.pen_features[frame, 3:6])
            raw_sample = self._last_pose_sample
        self._check_pen_position(resolved)
        if state is None:
            state = self._read_state()
        observation = build_policy_observation(
            self.reference.command[frame],
            state.q,
            state.dq,
            resolved.pose_xyzw,
            self._last_raw_action,
        )
        raw = np.asarray(self.policy.act(observation), dtype=np.float32)
        if self.state is DeploymentState.HOLD:
            hold_ramp_ticks = int(round(self.config.hold_ramp_s * CTRL_HZ))
            if hold_ramp_ticks > 0 and self.clock.tick < hold_ramp_ticks:
                frac = float(self.clock.tick + 1) / float(hold_ramp_ticks)
                ramp_gain = frac * frac * (3.0 - 2.0 * frac)
                effective_raw = (raw * np.float32(ramp_gain)).astype(np.float32)
            else:
                effective_raw = raw
            max_speed_rad_s = self.config.hold_max_speed_rad_s
        else:
            effective_raw = raw
            max_speed_rad_s = self.config.max_target_speed_rad_s
        processed, target = self.action_filter.step(
            effective_raw, self.reference.joint_pos[frame]
        )
        sent = self._send_command(
            target,
            resolved=resolved,
            max_speed_rad_s=max_speed_rad_s,
            measured=state.q,
            max_tracking_lead_rad=self._tracking_lead_rad,
        )
        self._last_raw_action = effective_raw.copy()
        self._record_telemetry(
            frame, state, resolved, sent, effective_raw, raw_sample=raw_sample
        )
        self.clock.step()
        self.policy_ticks += 1
        self._publish_frame(frame)
        self._emit_status(frame, state, resolved, effective_raw, processed)

    def _check_pen_position(self, resolved):
        position = np.asarray(resolved.position, dtype=np.float64)
        z = float(position[2])
        if z < -DEX5S_MAX_DROP_BELOW_PALM_M:
            raise PenDropFault(
                f"Pen dropped below palm: z={z * 1000.0:.1f} mm < "
                f"-{DEX5S_MAX_DROP_BELOW_PALM_M * 1000.0:.0f} mm"
            )
        norm = float(np.linalg.norm(position))
        if norm > PEN_POS_BOUND_M:
            raise PenDropFault(
                f"Pen left workspace: |position|={norm:.3f} m > "
                f"{PEN_POS_BOUND_M:.2f} m"
            )

    def _record_telemetry(
        self, frame, state, resolved, target, raw_action, raw_sample=None
    ):
        telemetry = self._telemetry
        if telemetry is None:
            return
        now = self._monotonic()
        if resolved is None:
            pen_pose = np.full(7, np.nan, dtype=np.float64)
            pose_age = np.nan
        else:
            pen_pose = np.asarray(resolved.pose_xyzw, dtype=np.float64).copy()
            pose_age = max(
                self._wall_time() - resolved.timestamp,
                now - resolved.received,
            )
        if raw_sample is None:
            raw_pen_pose = np.full(7, np.nan, dtype=np.float64)
            pose_mode = ""
            pose_directed = False
        else:
            raw_pen_pose = np.asarray(
                raw_sample.pose_xyzw, dtype=np.float64
            ).copy()
            pose_mode = raw_sample.mode
            pose_directed = bool(getattr(raw_sample, "directed", False))
        temperatures_wire = np.asarray(state.temperatures_wire, dtype=np.float64)
        telemetry["t_mono"].append(now)
        telemetry["state"].append(self.state.value)
        telemetry["frame"].append(int(frame))
        telemetry["q"].append(np.asarray(state.q, dtype=np.float64).copy())
        telemetry["dq"].append(np.asarray(state.dq, dtype=np.float64).copy())
        telemetry["tau"].append(np.asarray(state.tau, dtype=np.float64).copy())
        telemetry["target"].append(np.asarray(target, dtype=np.float64).copy())
        telemetry["raw_action"].append(
            np.asarray(raw_action, dtype=np.float32).copy()
        )
        telemetry["pen_pose"].append(pen_pose)
        telemetry["pose_age_s"].append(float(pose_age))
        telemetry["max_temp_c"].append(float(state.max_temperature_c))
        telemetry["state_seq"].append(int(state.seq))
        telemetry["raw_pen_pose"].append(raw_pen_pose)
        telemetry["pose_mode"].append(str(pose_mode))
        telemetry["pose_directed"].append(pose_directed)
        telemetry["temperatures_max_per_motor"].append(
            wire_to_model(temperatures_wire.max(axis=1))
        )

    def _save_telemetry(self):
        telemetry = self._telemetry
        if telemetry is None or not telemetry["t_mono"]:
            return
        path = Path(self.config.log_path)
        if (path.exists() and path.is_dir()) or path.suffix.lower() != ".npz":
            stamp = time.strftime(
                "%Y%m%d_%H%M%S", time.localtime(self._wall_time())
            )
            path = path / f"{stamp}_{self.reference.clip_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.asarray(rows) for key, rows in telemetry.items()}
        arrays["state_seq"] = arrays["state_seq"].astype(np.int64)
        arrays["pose_directed"] = arrays["pose_directed"].astype(np.bool_)
        arrays["clip_id"] = np.asarray(str(self.reference.clip_id))
        arrays["stop_reason"] = np.asarray(str(self.reason))
        arrays["joint_names"] = np.asarray(DEX5S_JOINT_ORDER)
        arrays["kp_vec"] = np.asarray(self._kp_vec, dtype=np.float64)
        arrays["kd_vec"] = np.asarray(self._kd_vec, dtype=np.float64)
        arrays["ref_joint_pos_0"] = np.asarray(
            self.reference.joint_pos[0], dtype=np.float64
        )
        np.savez_compressed(path, **arrays)
        self._log(f"telemetry: saved {len(telemetry['t_mono'])} ticks to {path}")

    def _emit_status(self, frame, state, resolved, raw, processed):
        now = self._monotonic()
        if (
            self._last_status_time is not None
            and now - self._last_status_time < self.status_period_s
        ):
            return
        self._last_status_time = now
        pose_age = max(
            self._wall_time() - resolved.timestamp,
            now - resolved.received,
        )
        self._log(
            f"[status] state={self.state.value} frame={frame} "
            f"pose_age={pose_age:.3f}s temp={state.max_temperature_c:.1f}C "
            f"raw_max={float(np.max(np.abs(raw))):.3f} "
            f"res_max={float(np.max(np.abs(processed))):.3f} "
            f"guard={self.target_guard.interventions}"
        )

    def _finish_tick(self):
        now = self._monotonic()
        lateness = now - self._deadline
        if lateness > self.config.max_loop_overrun_s:
            raise LoopOverrun(
                f"Control loop missed its {CTRL_DT:.2f} s deadline by {lateness:.3f} s"
            )
        next_deadline = self._deadline + CTRL_DT
        if next_deadline <= now:
            self._deadline = now
            return
        self._deadline = next_deadline
        remaining = self._deadline - self._monotonic()
        if remaining > 0.0:
            self._sleep(remaining)

    def _abort_neutral_ramp(self):
        self._set_state(DeploymentState.ESTOP)
        self.reason = (
            f"{self.reason}; immediate release" if self.reason else "immediate release"
        )
        self._log("immediate release requested during neutral ramp")

    def _neutral_ramp(self, *, immediate):
        if immediate:
            return
        start = np.clip(
            self._last_q, self.command_limits[:, 0], self.command_limits[:, 1]
        )
        max_delta = float(np.max(np.abs(self._neutral_target - start)))
        min_ease_s = (
            math.ceil(1.5 * max_delta / (self.config.max_target_speed_rad_s * CTRL_DT))
            * CTRL_DT
        )
        effective_ease_s = max(self.config.neutral_ease_s, min_ease_s)
        self._deadline = self._monotonic()

        def tick(sample):
            if self.signal_guard.immediate:
                self._abort_neutral_ramp()
                return False
            self._read_state()
            try:
                self._send_command(sample, stop_on_request=False)
            except _StopRequest:
                self._abort_neutral_ramp()
                return False
            if self.state is DeploymentState.RETURN_NEUTRAL:
                self._publish_frame(self.clock.frame)
            self._finish_tick()
            return True

        for sample in smoothstep_ramp(
            start, self._neutral_target, effective_ease_s, CTRL_HZ
        ):
            if not tick(sample):
                return
        settle_ticks = max(10, int(round(effective_ease_s * CTRL_HZ)))
        while (
            settle_ticks > 0
            and float(
                np.max(np.abs(self.target_guard.last_target - self._neutral_target))
            )
            > 1e-6
        ):
            settle_ticks -= 1
            if not tick(self._neutral_target):
                return
