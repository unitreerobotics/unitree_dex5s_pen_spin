"""Uniform cylindrical shaft aligned with the local X axis."""

import math
from functools import partial
from pathlib import Path

import mujoco

from ..backend.source import MjcfAssetCfg

PEN_XML = Path(__file__).parent / "resources/cylinder_pen/pen.xml"
PEN_DIAMETER_M = 0.016
PEN_LENGTH_M = 0.230
PEN_MASS_KG = 0.035


def get_pen_spec(*, mass: float = PEN_MASS_KG) -> mujoco.MjSpec:
    if not 0 < mass < math.inf:
        raise ValueError(f"Pen mass must be finite and positive (kg), got {mass}")
    spec = mujoco.MjSpec.from_file(str(PEN_XML))
    # Let MuJoCo resolve the shaft's principal frame from the MJCF geometry.
    nominal = spec.compile().body("pen")
    body = spec.body("pen")
    body.ipos = nominal.ipos
    body.iquat = nominal.iquat
    body.inertia = nominal.inertia * (mass / nominal.mass.item())
    body.mass = mass
    body.explicitinertial = True
    return spec


def build_cylinder_pen_cfg(mass: float = PEN_MASS_KG) -> MjcfAssetCfg:
    return MjcfAssetCfg(spec_fn=partial(get_pen_spec, mass=mass))
