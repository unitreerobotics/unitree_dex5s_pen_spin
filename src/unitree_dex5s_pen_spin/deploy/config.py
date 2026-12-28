"""Deployment constants, production asset limits, and runtime configuration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.hand.core.dex5s_limits import (
    LIMIT_PARAMETERS,
    LIMIT_SCALE_MODE,
    joint_limit_values,
)
from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S

from .kinematics import USD_JOINT_LIMITS_RAD

CTRL_HZ = 50
CTRL_DT = 0.02
OBS_DIM = 163
COMMAND_DIM = 91
ACTION_SCALE = 0.5
RESIDUAL_CLIP = (-0.6, 0.6)
ACTION_ALPHA = 0.3
JOINT_VEL_SCALE = 0.25
PEN_POS_BOUND_M = 0.25
DEX5S_MAX_DROP_BELOW_PALM_M = 0.07
INIT_HOLD_S = 1.0
INIT_HOLD_TICKS = 50
DEFAULT_HOLD_S = 2.0
DEFAULT_HOLD_RAMP_S = 0.2
DEFAULT_HOLD_MAX_SPEED_RAD_S = 1.5
DEFAULT_MAX_TRACKING_LEAD_RAD = 0.40

DEFAULT_KP = 2.2
DEFAULT_KD = 0.08
PROXIMAL_LARGE_JOINTS = frozenset(
    (
        "right_thumb_pitch_joint",
        "right_thumb_roll_joint",
        "right_thumb_yaw1_joint",
        "right_little_finger_pitch_joint",
        "right_index_finger_roll1_joint",
        "right_middle_finger_roll1_joint",
        "right_ring_finger_roll1_joint",
        "right_little_finger_roll1_joint",
    )
)
FINGER_ROLL1_JOINTS = frozenset(
    (
        "right_index_finger_roll1_joint",
        "right_middle_finger_roll1_joint",
        "right_ring_finger_roll1_joint",
        "right_little_finger_roll1_joint",
    )
)

WIRE_JOINT_ORDER = (
    *(
        f"right_{finger}_finger_{joint}_joint"
        for finger in ("index", "middle", "ring")
        for joint in ("roll1", "yaw", "roll2", "roll3")
    ),
    *(
        f"right_little_finger_{joint}_joint"
        for joint in ("pitch", "roll1", "yaw", "roll2", "roll3")
    ),
    *(
        f"right_thumb_{joint}_joint"
        for joint in ("pitch", "roll", "yaw1", "yaw2", "yaw3")
    ),
)
if len(WIRE_JOINT_ORDER) != len(DEX5S_JOINT_ORDER) or set(WIRE_JOINT_ORDER) != set(
    DEX5S_JOINT_ORDER
):
    raise ValueError("Wire joint order must be a permutation of DEX5S_JOINT_ORDER")

# Model joint index -> wire motor index and the inverse, both resolved by name.
JOINT_TO_WIRE_INDEX = np.array(
    [WIRE_JOINT_ORDER.index(name) for name in DEX5S_JOINT_ORDER], dtype=np.intp
)
WIRE_TO_MODEL_INDEX = np.array(
    [DEX5S_JOINT_ORDER.index(name) for name in WIRE_JOINT_ORDER], dtype=np.intp
)

FLIPPED_JOINTS = (
    "right_thumb_pitch_joint",
    "right_little_finger_pitch_joint",
    "right_little_finger_roll1_joint",
)

POSE_MAX_AGE_S = 0.50
STATE_TIMEOUT_S = 0.2
STARTUP_TIMEOUT_S = 5.0
MAX_TEMPERATURE_LIMIT_C = 120.0
TEMPERATURE_LIMIT_C = MAX_TEMPERATURE_LIMIT_C
MAX_TARGET_SPEED_RAD_S = 8.0
TAKEOVER_TOLERANCE_RAD = 0.15
MOVE_EASE_S = 2.0
NEUTRAL_EASE_S = 2.0
NEUTRAL_POSE_RAD = np.zeros(len(DEX5S_JOINT_ORDER), dtype=np.float64)
_OPEN_SPLAY_ABDUCTION_RAD = {
    "right_index_finger_yaw_joint": 0.25,
    "right_middle_finger_yaw_joint": 0.08,
    "right_ring_finger_yaw_joint": -0.08,
    "right_little_finger_yaw_joint": -0.25,
}
OPEN_SPLAY_POSE_RAD = tuple(
    _OPEN_SPLAY_ABDUCTION_RAD.get(name, 0.0) for name in DEX5S_JOINT_ORDER
)
PLACEMENT_MAX_POS_M = 0.05
PLACEMENT_MAX_SHAFT_DEG = 60.0
MAX_LOOP_OVERRUN_S = 0.1


def _gain_scalar(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and non-negative")
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be finite and non-negative") from None
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return scalar


def resolve_motor_gains(
    kp, kd, large_kp=None, large_kd=None, roll1_kp=None, roll1_kd=None
):
    """Return per-joint ``(kp, kd)`` float64 vectors in ``DEX5S_JOINT_ORDER``.

    The eight large proximal joints use ``large_kp``/``large_kd`` when given.
    The four finger ``roll1`` joints use ``roll1_kp``/``roll1_kd`` when given,
    taking precedence over the large-proximal overrides.  Unset overrides fall
    back to the nominal ``kp``/``kd``.
    """
    nominal_kp = _gain_scalar(kp, "kp")
    nominal_kd = _gain_scalar(kd, "kd")
    proximal_kp = nominal_kp if large_kp is None else _gain_scalar(large_kp, "large_kp")
    proximal_kd = nominal_kd if large_kd is None else _gain_scalar(large_kd, "large_kd")
    finger_roll1_kp = (
        proximal_kp if roll1_kp is None else _gain_scalar(roll1_kp, "roll1_kp")
    )
    finger_roll1_kd = (
        proximal_kd if roll1_kd is None else _gain_scalar(roll1_kd, "roll1_kd")
    )
    kp_vec = np.full(len(DEX5S_JOINT_ORDER), nominal_kp, dtype=np.float64)
    kd_vec = np.full(len(DEX5S_JOINT_ORDER), nominal_kd, dtype=np.float64)
    for index, name in enumerate(DEX5S_JOINT_ORDER):
        if name in FINGER_ROLL1_JOINTS:
            kp_vec[index] = finger_roll1_kp
            kd_vec[index] = finger_roll1_kd
        elif name in PROXIMAL_LARGE_JOINTS:
            kp_vec[index] = proximal_kp
            kd_vec[index] = proximal_kd
    return kp_vec, kd_vec


def load_joint_parameters(parameters_path=None):
    """Validate the production SysID JSON and return its limit arrays in model order.

    Returns ``(reference_rad, scales, joint_limits_rad)``, each a float64
    ``(22, 2)`` array ordered by ``DEX5S_JOINT_ORDER``.
    """
    path = (
        Path(parameters_path)
        if parameters_path is not None
        else PRODUCTION_DEX5S.parameters_path
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != PRODUCTION_DEX5S.schema:
        raise ValueError(f"{path} requires schema {PRODUCTION_DEX5S.schema}")
    if payload.get("joint_limit_scale_mode") != LIMIT_SCALE_MODE:
        raise ValueError(f"Expected joint_limit_scale_mode={LIMIT_SCALE_MODE!r}")
    rows = payload.get("joints")
    if not isinstance(rows, list) or len(rows) != len(DEX5S_JOINT_ORDER):
        raise ValueError("Expected all 22 named joints")
    names = [row.get("name") if isinstance(row, dict) else None for row in rows]
    if len(set(names)) != len(names) or set(names) != set(DEX5S_JOINT_ORDER):
        raise ValueError("Named joints must cover DEX5S_JOINT_ORDER exactly once")
    by_name = dict(zip(names, rows))

    reference = np.empty((len(DEX5S_JOINT_ORDER), 2), dtype=np.float64)
    scales = np.empty_like(reference)
    limits = np.empty_like(reference)
    for index, name in enumerate(DEX5S_JOINT_ORDER):
        row = by_name[name]
        reference_values = np.asarray(row.get("joint_limits_reference_rad"), dtype=np.float64)
        limit_values = np.asarray(row.get("joint_limits_rad"), dtype=np.float64)
        fitted = row.get("fitted")
        if not isinstance(fitted, dict) or any(key not in fitted for key in LIMIT_PARAMETERS):
            raise ValueError(f"{name}: missing fitted joint-limit scales")
        scale_values = np.array([fitted[key] for key in LIMIT_PARAMETERS], dtype=np.float64)
        if reference_values.shape != (2,) or limit_values.shape != (2,):
            raise ValueError(f"{name}: expected two joint limits")
        if (
            not np.isfinite(reference_values).all()
            or not np.isfinite(limit_values).all()
            or reference_values[0] >= reference_values[1]
            or not np.isfinite(scale_values).all()
            or (scale_values <= 0).any()
        ):
            raise ValueError(f"{name}: invalid reference limits or scales")
        scaled = joint_limit_values(reference_values, scale_values)
        if (
            not np.isfinite(scaled).all()
            or scaled[0] >= scaled[1]
            or limit_values[0] >= limit_values[1]
        ):
            raise ValueError(f"{name}: scaled joint limits require finite lower < upper")
        if not np.allclose(scaled, limit_values, rtol=1e-9, atol=1e-9):
            raise ValueError(
                f"{name}: joint_limits_rad disagrees with {LIMIT_SCALE_MODE} scaling"
            )
        reference[index] = reference_values
        scales[index] = scale_values
        limits[index] = limit_values
    return reference, scales, limits


def _contract_limit(value, *, upper):
    """Move a bound inward to the nearest float32 value inside the exact and 6-decimal limits."""
    quantized = np.float32(value)
    if upper:
        if float(quantized) > value:
            quantized = np.nextafter(quantized, np.float32(-np.inf))
        while float(quantized) > round(float(quantized), 6):
            quantized = np.nextafter(quantized, np.float32(-np.inf))
    else:
        if float(quantized) < value:
            quantized = np.nextafter(quantized, np.float32(np.inf))
        while float(quantized) < round(float(quantized), 6):
            quantized = np.nextafter(quantized, np.float32(np.inf))
    return float(quantized)


def load_command_limits(parameters_path=None):
    """Intersect fitted command limits with USD limits and contract to float32 interior.

    Bounds whose float64 values would round outward as Dex5s DDS float32 targets
    are moved inward to the neighboring float32 value.
    """
    _, _, limits = load_joint_parameters(parameters_path)
    lower = np.maximum(limits[:, 0], USD_JOINT_LIMITS_RAD[:, 0])
    upper = np.minimum(limits[:, 1], USD_JOINT_LIMITS_RAD[:, 1])
    if (lower >= upper).any():
        raise ValueError("Command joint limits are empty after USD intersection")
    lower = np.array(
        [_contract_limit(value, upper=False) for value in lower], dtype=np.float64
    )
    upper = np.array(
        [_contract_limit(value, upper=True) for value in upper], dtype=np.float64
    )
    if (lower >= upper).any():
        raise ValueError("Command joint limits are empty after float32 contraction")
    return np.stack((lower, upper), axis=1)


@dataclass
class DeploymentConfig:
    """Runtime settings shared by the deployment CLI and control loop."""

    clip: str = "clip_002"
    pose_endpoint: str = "tcp://127.0.0.1:5565"
    frame_endpoint: str | None = None
    dds_interface: str = "lo"
    domain_id: int = 0
    kp: float = DEFAULT_KP
    kd: float = DEFAULT_KD
    large_kp: float | None = None
    large_kd: float | None = None
    roll1_kp: float | None = None
    roll1_kd: float | None = None
    pose_max_age_s: float = POSE_MAX_AGE_S
    state_timeout_s: float = STATE_TIMEOUT_S
    startup_timeout_s: float = STARTUP_TIMEOUT_S
    temperature_limit_c: float = TEMPERATURE_LIMIT_C
    max_target_speed_rad_s: float = MAX_TARGET_SPEED_RAD_S
    hold_s: float = DEFAULT_HOLD_S
    hold_ramp_s: float = DEFAULT_HOLD_RAMP_S
    hold_max_speed_rad_s: float = DEFAULT_HOLD_MAX_SPEED_RAD_S
    max_tracking_lead_rad: float | None = DEFAULT_MAX_TRACKING_LEAD_RAD
    takeover_tolerance_rad: float = TAKEOVER_TOLERANCE_RAD
    move_ease_s: float = MOVE_EASE_S
    neutral_ease_s: float = NEUTRAL_EASE_S
    neutral_pose_rad: np.ndarray = field(default_factory=lambda: NEUTRAL_POSE_RAD.copy())
    placement_max_pos_m: float = PLACEMENT_MAX_POS_M
    placement_max_shaft_deg: float = PLACEMENT_MAX_SHAFT_DEG
    max_loop_overrun_s: float = MAX_LOOP_OVERRUN_S
    wait_for_confirmation: bool = True
    return_to_neutral: bool = False
    log_path: Path | None = None

    def __post_init__(self):
        if (
            not math.isfinite(self.temperature_limit_c)
            or not 0.0 < self.temperature_limit_c <= MAX_TEMPERATURE_LIMIT_C
        ):
            raise ValueError(
                f"temperature_limit_c must be finite and in "
                f"(0, {MAX_TEMPERATURE_LIMIT_C:.1f}]"
            )
