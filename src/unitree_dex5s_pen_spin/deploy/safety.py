"""Shutdown signals, fault types, and smooth joint ramps for deployment."""

from __future__ import annotations

import signal

import numpy as np


class SafetyFault(RuntimeError):
    """Base exception for faults that require releasing the hand."""


class LoopOverrun(SafetyFault):
    """Raised when the real-time control loop misses its deadline budget."""


class TakeoverFault(SafetyFault):
    """Raised when the measured pose is too far from the command limits to arm."""


def smoothstep_ramp(start_q, end_q, duration_s, hz=50):
    """Return a generator of joint targets from start_q to end_q.

    Samples the cubic smoothstep ``3u^2 - 2u^3`` at ``hz`` over ``duration_s``
    seconds, including both endpoints.  Both end slopes are zero, so the first
    command does not jump and the final command arrives at rest.
    """
    start = np.asarray(start_q, dtype=np.float64)
    end = np.asarray(end_q, dtype=np.float64)
    if start.ndim != 1 or start.shape != end.shape or start.size == 0:
        raise ValueError("smoothstep_ramp endpoints must be non-empty matching 1-D arrays")
    if not np.isfinite(start).all() or not np.isfinite(end).all():
        raise ValueError("smoothstep_ramp endpoints must be finite")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be finite and positive")
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be finite and positive")

    steps = max(1, int(round(float(duration_s) * float(hz))))
    delta = end - start

    def samples():
        for index in range(steps + 1):
            if index == 0:
                yield start.copy()
            elif index == steps:
                yield end.copy()
            else:
                u = index / steps
                blend = u * u * (3.0 - 2.0 * u)
                yield start + blend * delta

    return samples()


class SignalGuard:
    """Turn termination signals into a two-stage shutdown request.

    The first SIGINT/SIGTERM/SIGHUP requests a graceful stop at the next safe
    point, releasing the hand immediately in place or easing to neutral first
    when ``--return-neutral`` is set.  A second signal forces immediate
    emergency release even during a neutral ramp.  SIGTSTP is ignored while
    armed so the control loop cannot be suspended with energized motors.
    Previous handlers are restored on exit.
    """

    _HANDLED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    _IGNORED = signal.SIGTSTP

    def __init__(self):
        self._count = 0
        self._last_signal = None
        self._previous = {}
        self._armed = False

    def __enter__(self):
        if self._armed:
            raise RuntimeError("SignalGuard is already armed")
        self._previous = {
            signum: signal.getsignal(signum)
            for signum in (*self._HANDLED, self._IGNORED)
        }
        for signum in self._HANDLED:
            signal.signal(signum, self._handle)
        signal.signal(self._IGNORED, signal.SIG_IGN)
        self._armed = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._armed:
            for signum, previous in self._previous.items():
                signal.signal(signum, previous)
            self._previous.clear()
            self._armed = False
        return False

    def _handle(self, signum, frame):
        self._count += 1
        self._last_signal = signum

    @property
    def count(self):
        return self._count

    @property
    def requested(self):
        return self._count > 0

    @property
    def immediate(self):
        return self._count >= 2

    @property
    def last_signal(self):
        return self._last_signal
