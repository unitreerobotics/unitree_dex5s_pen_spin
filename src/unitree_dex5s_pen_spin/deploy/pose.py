"""FP5D palm-frame pen pose transport, shaft-sign resolution, and placement gate."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .safety import SafetyFault

POSE_FRAME = "palm_link"
POSE_QUATERNION_ORDER = "wxyz"
MAX_FUTURE_S = 0.05
DEFAULT_MAX_AGE_S = 0.50
DEFAULT_STARTUP_TIMEOUT_S = 1.0

_QUAT_180_Z = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
_NO_MESSAGE = object()


class PoseFault(SafetyFault):
    """Raised when the FP5D stream violates the pose protocol or is stale."""


class PoseTimeout(PoseFault):
    """Raised when no fresh valid FP5D pose is available within max_age."""


def _unit_axis(values, name):
    axis = np.asarray(values, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        raise ValueError(f"{name} must be nonzero")
    return axis / norm


def _quat_axis(quat_xyzw):
    x, y, z, w = quat_xyzw
    return np.array(
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
        dtype=np.float64,
    )


def _quat_multiply_xyzw(left, right):
    x1, y1, z1, w1 = left
    x2, y2, z2, w2 = right
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class PoseSample:
    """Accepted palm-frame pose with a directed local +X shaft axis."""

    position: np.ndarray
    quaternion: np.ndarray
    timestamp: float
    received: float
    mode: str = ""

    @property
    def axis(self):
        return _quat_axis(self.quaternion)

    @property
    def pose_xyzw(self):
        return np.concatenate((self.position.astype(np.float64), self.quaternion))

    def with_axis(self, axis):
        """Return the same pose with local +X oriented to the resolved axis."""
        resolved = _unit_axis(axis, "resolved axis")
        current = self.axis
        alignment = float(np.dot(current, resolved))
        if abs(alignment) < 1.0 - 1e-6:
            raise ValueError("Resolved axis must be parallel to the measured pen shaft")
        if alignment >= 0.0:
            quaternion = self.quaternion.copy()
        else:
            quaternion = _quat_multiply_xyzw(self.quaternion, _QUAT_180_Z)
            quaternion /= np.linalg.norm(quaternion)
        return PoseSample(
            position=self.position.copy(),
            quaternion=quaternion,
            timestamp=self.timestamp,
            received=self.received,
            mode=self.mode,
        )


class PoseAdapter:
    """Read the latest valid FP5D palm-link pose from a conflated ZMQ stream.

    Brief dropouts up to ``max_age`` return the last valid pose.  Before the
    first valid frame arrives, polls raise non-latching ``PoseTimeout`` until
    ``startup_timeout_s`` elapses.  Protocol violations raise and latch
    ``PoseFault``; loss of freshness raises and latches ``PoseTimeout``.  A
    stale packet is skipped rather than treated as a protocol fault.  Passing
    ``clip=None`` disables clip-label matching.  A default or fabricated pose is
    never returned.
    """

    def __init__(
        self,
        endpoint,
        clip=None,
        max_age=DEFAULT_MAX_AGE_S,
        *,
        socket=None,
        startup_timeout_s=DEFAULT_STARTUP_TIMEOUT_S,
    ):
        if not np.isfinite(max_age) or max_age <= 0:
            raise ValueError("pose max_age must be finite and positive")
        if not np.isfinite(startup_timeout_s) or startup_timeout_s <= 0:
            raise ValueError("pose startup_timeout_s must be finite and positive")
        self.endpoint = endpoint
        self.clip = clip
        self.max_age = float(max_age)
        self.startup_timeout_s = float(startup_timeout_s)
        self.sample = None
        self.timestamp = -np.inf
        self.received = -np.inf
        self._last_stale_age = None
        self._socket = socket
        self._zmq = None
        self._fault = None
        self._connected_at = None

    @property
    def fault(self):
        return self._fault

    def connect(self):
        if self._socket is not None:
            return
        import zmq

        socket = zmq.Context.instance().socket(zmq.SUB)
        socket.setsockopt(zmq.CONFLATE, 1)
        socket.subscribe(b"")
        try:
            socket.connect(self.endpoint)
        except zmq.ZMQError:
            socket.close(linger=0)
            raise
        self._socket = socket
        self._zmq = zmq
        self._connected_at = None

    def close(self):
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        self._zmq = None
        self._connected_at = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _receive(self):
        if self._socket is None:
            self.connect()
        if self._zmq is None:
            return self._socket.recv_json()
        try:
            return self._socket.recv_json(flags=self._zmq.NOBLOCK)
        except self._zmq.Again:
            return _NO_MESSAGE

    def _update(self, msg, now, mono):
        if (
            not isinstance(msg, dict)
            or msg.get("frame") != POSE_FRAME
            or msg.get("quaternion_order") != POSE_QUATERNION_ORDER
        ):
            raise PoseFault(f"Expected {POSE_FRAME} and {POSE_QUATERNION_ORDER}")
        if self.clip is not None and msg.get("clip") != self.clip:
            raise PoseFault(f"Observer must use --clip {self.clip}")
        try:
            stamp = float(msg["timestamp"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise PoseFault("FP5D message has no numeric timestamp") from exc
        if not np.isfinite(stamp) or now - stamp < -MAX_FUTURE_S:
            raise PoseFault("Unsynchronized or future FP5D timestamp")
        age = now - stamp
        if age > self.max_age:
            self._last_stale_age = age
            return None
        if msg.get("valid") is not True or stamp <= self.timestamp:
            return None
        pen = msg.get("pen")
        if not isinstance(pen, dict):
            raise PoseFault("Expected a finite XYZ position and nonzero wxyz quaternion")
        try:
            position = np.asarray(pen["position"], dtype=np.float64)
            quaternion_wxyz = np.asarray(pen["quaternion"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise PoseFault("Expected a finite XYZ position and nonzero wxyz quaternion") from exc
        norm = np.linalg.norm(quaternion_wxyz) if quaternion_wxyz.shape == (4,) else np.inf
        if (
            position.shape != (3,)
            or quaternion_wxyz.shape != (4,)
            or not np.isfinite(position).all()
            or not np.isfinite(quaternion_wxyz).all()
            or not 1e-8 <= norm < np.inf
        ):
            raise PoseFault("Expected a finite XYZ position and nonzero wxyz quaternion")
        # Wire quaternions are wxyz; deployment observables use xyzw.
        quaternion = np.roll(quaternion_wxyz, -1) / norm
        mode = msg.get("mode", "")
        sample = PoseSample(
            position=position,
            quaternion=quaternion,
            timestamp=stamp,
            received=mono,
            mode="" if mode is None else str(mode),
        )
        self.sample = sample
        self.timestamp = stamp
        self.received = mono
        self._last_stale_age = None
        return sample

    def poll(self, now=None, mono=None, *, latch_timeout=True):
        if self._fault is not None:
            raise self._fault
        now = time.time() if now is None else float(now)
        mono = time.monotonic() if mono is None else float(mono)
        if self._connected_at is None:
            self._connected_at = mono
        try:
            message = self._receive()
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            fault = PoseFault(f"Malformed FP5D message: {exc}")
            self._fault = fault
            raise fault from exc
        if message is not _NO_MESSAGE:
            try:
                self._update(message, now, mono)
            except PoseFault as fault:
                self._fault = fault
                raise
        if self.sample is None:
            if self._last_stale_age is None:
                message = "Waiting for a fresh FP5D pose"
            else:
                message = (
                    f"Waiting for a fresh FP5D pose (last packet age "
                    f"{self._last_stale_age * 1000.0:.0f} ms > "
                    f"{self.max_age * 1000.0:.0f} ms)"
                )
            fault = PoseTimeout(message)
            if latch_timeout and mono - self._connected_at > self.startup_timeout_s:
                self._fault = fault
            raise fault
        wall_age = now - self.timestamp
        mono_age = mono - self.received
        if not (-MAX_FUTURE_S <= wall_age <= self.max_age) or not 0.0 <= mono_age <= self.max_age:
            fault = PoseTimeout(
                f"No fresh FP5D pose within {self.max_age:.2f} s: "
                f"wall age {wall_age * 1000.0:.0f} ms, monotonic age {mono_age * 1000.0:.0f} ms"
            )
            if latch_timeout:
                self._fault = fault
            raise fault
        return self.sample

    def latest(self, now=None, mono=None):
        return self.poll(now=now, mono=mono)


class AxisSignResolver:
    """Resolve the arbitrary +/- branch of the cylindrical pen's local +X axis."""

    def __init__(self, reset_gap_s=0.3):
        if not np.isfinite(reset_gap_s) or reset_gap_s < 0:
            raise ValueError("reset_gap_s must be finite and non-negative")
        self.reset_gap_s = float(reset_gap_s)
        self.last_axis = None
        self.last_stamp = None

    def reset(self):
        self.last_axis = None
        self.last_stamp = None

    def resolve(self, axis, reference_axis=None, stamp=None):
        measured = _unit_axis(axis, "measured shaft axis")
        if stamp is not None:
            stamp = float(stamp)
            if not np.isfinite(stamp):
                raise ValueError("stamp must be finite")
        reacquire = self.last_axis is None or (
            stamp is not None
            and self.last_stamp is not None
            and stamp - self.last_stamp > self.reset_gap_s
        )
        if reacquire:
            if reference_axis is None:
                raise ValueError("AxisSignResolver requires a reference axis for initial acquisition")
            reference = _unit_axis(reference_axis, "reference shaft axis")
            resolved = measured if float(np.dot(measured, reference)) >= 0.0 else -measured
        else:
            resolved = measured if float(np.dot(measured, self.last_axis)) >= 0.0 else -measured
        self.last_axis = resolved.copy()
        if stamp is not None:
            self.last_stamp = stamp
        return resolved

    def resolve_sample(self, sample, reference_axis=None, stamp=None):
        stamp = sample.received if stamp is None else stamp
        resolved = self.resolve(sample.axis, reference_axis, stamp)
        return sample.with_axis(resolved)


@dataclass(frozen=True)
class PlacementResult:
    passed: bool
    position_error_m: float
    shaft_angle_deg: float
    message: str


class PlacementGate:
    """Check the initial resolved pen pose against the reference frame-0 pose."""

    def __init__(self, max_pos_m=0.05, max_shaft_deg=60.0):
        if not np.isfinite(max_pos_m) or max_pos_m <= 0:
            raise ValueError("max_pos_m must be finite and positive")
        if not np.isfinite(max_shaft_deg) or not 0 < max_shaft_deg <= 180:
            raise ValueError("max_shaft_deg must be finite and in (0, 180]")
        self.max_pos_m = float(max_pos_m)
        self.max_shaft_deg = float(max_shaft_deg)

    def check(self, sample, reference_pose):
        if isinstance(reference_pose, PoseSample):
            ref_position = np.asarray(reference_pose.position, dtype=np.float64)
            ref_axis = reference_pose.axis
        else:
            reference = np.asarray(reference_pose, dtype=np.float64)
            if reference.shape != (7,) or not np.isfinite(reference).all():
                raise ValueError("reference_pose must be a finite 7-element xyzw pose")
            quaternion = reference[3:]
            norm = np.linalg.norm(quaternion)
            if norm < 1e-8:
                raise ValueError("reference_pose quaternion must be nonzero")
            ref_position = reference[:3]
            ref_axis = _quat_axis(quaternion / norm)

        position = np.asarray(sample.position, dtype=np.float64)
        axis = _unit_axis(sample.axis, "sample shaft axis")
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("sample position must be a finite 3-vector")
        position_error_m = float(np.linalg.norm(position - ref_position))
        shaft_angle_deg = float(
            np.degrees(np.arccos(np.clip(float(np.dot(axis, ref_axis)), -1.0, 1.0)))
        )
        hints = []
        if position_error_m > self.max_pos_m + 1e-9:
            hints.append(
                f"move pen {position_error_m * 1000:.0f} mm toward the reference pose "
                f"(limit {self.max_pos_m * 1000:.0f} mm)"
            )
        if shaft_angle_deg > self.max_shaft_deg + 1e-9:
            hints.append(
                f"turn pen {shaft_angle_deg:.1f} deg toward the reference shaft "
                f"(limit {self.max_shaft_deg:.1f} deg)"
            )
        passed = not hints
        if passed:
            message = (
                f"Placement ok: position error {position_error_m * 1000:.1f} mm, "
                f"shaft angle {shaft_angle_deg:.1f} deg"
            )
        else:
            message = "Placement rejected: " + "; ".join(hints)
        return PlacementResult(
            passed=passed,
            position_error_m=position_error_m,
            shaft_angle_deg=shaft_angle_deg,
            message=message,
        )
