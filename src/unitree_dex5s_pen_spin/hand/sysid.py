"""Apply the immutable identified joint-parameter data to a robot asset config."""

import json
import math
from pathlib import Path

import torch

from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.hand.core.dex5s_limits import (
    LIMIT_PARAMETERS,
    LIMIT_SCALE_MODE,
    joint_limit_values,
)
from unitree_dex5s_pen_spin.hand.sim.assets.dex5s_friction import PARAMETERS


def apply_identified_snapshot(robot, cfg):
    data = json.loads(Path(cfg.parameters_path).read_text())
    if data.get("schema") != "unitree_dex5s_sysid_v2" or data.get("joint_friction") != cfg.friction_model:
        raise ValueError("Identified parameter data and friction model differ")
    if data.get("friction_transition_speed") != cfg.friction_transition_speed:
        raise ValueError("Identified friction transition speed differs")
    rows = data["joints"]
    values = {row["name"]: row["fitted"] for row in rows}
    if len(rows) != 22 or set(values) != set(DEX5S_JOINT_ORDER):
        raise ValueError("Identified snapshot must cover all 22 named joints")
    for name, row in values.items():
        if set(row) != set(PARAMETERS + LIMIT_PARAMETERS):
            raise ValueError(f"{name}: expected fitted drive parameters and joint limit scales")
        if any(not math.isfinite(v) or v < 0 for v in row.values()) or row["armature"] <= 0:
            raise ValueError(f"{name}: invalid physical parameters")
        if row["friction"] < row["dynamic_friction"]:
            raise ValueError(f"{name}: static friction must be >= dynamic friction")
    mode = data["joint_limit_scale_mode"]
    if mode != LIMIT_SCALE_MODE:
        raise ValueError(f"Expected {LIMIT_SCALE_MODE} joint limits")
    for row in rows:
        name = row["name"]
        fitted = row["fitted"]
        reference = row.get("joint_limits_reference_rad")
        if (
            not isinstance(reference, list)
            or len(reference) != 2
            or not all(math.isfinite(v) for v in reference)
            or reference[0] >= reference[1]
            or any(fitted[k] <= 0 for k in LIMIT_PARAMETERS)
        ):
            raise ValueError(f"{name}: invalid reference joint limits or scales")
        limits = joint_limit_values(
            torch.tensor(reference, dtype=torch.float64),
            torch.tensor([fitted[k] for k in LIMIT_PARAMETERS], dtype=torch.float64),
        ).tolist()
        if limits[0] >= limits[1]:
            raise ValueError(f"{name}: scaled joint limits require lower < upper")
        exported = row.get("joint_limits_rad")
        if exported is not None and (
            len(exported) != 2
            or not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(exported, limits))
        ):
            raise ValueError(f"{name}: exported joint limits disagree with the declared scaling mode")
    fields = {"effort_limit": "joint_effort_limit"}
    actuator = robot.actuators["joints"]
    for key in PARAMETERS:
        setattr(actuator, fields.get(key, key), {n: row[key] for n, row in values.items()})
    robot.dex5s_joint_friction = cfg.friction_model
    robot.dex5s_friction_transition_speed = cfg.friction_transition_speed
    robot.dex5s_joint_limit_parameters = {
        row["name"]: {
            "reference_rad": row["joint_limits_reference_rad"],
            "scale_mode": mode,
            **{k: row["fitted"][k] for k in LIMIT_PARAMETERS},
        }
        for row in rows
    }
