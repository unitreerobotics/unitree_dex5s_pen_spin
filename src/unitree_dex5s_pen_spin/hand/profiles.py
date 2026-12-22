"""Bind the beta hand to its measured parameters and pinned geometry."""

from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
_BETA = ASSETS / "resources/dex5s_right"

BETA_20261103_USD_SHA256 = "a830dd571b34ced052ace84b6d0f981e758c9fe6b178a07bffaee2206b0701f1"


@dataclass(frozen=True)
class HandProfile:
    name: str
    revision: str
    schema: str
    dynamics_model: str
    parameters_path: Path
    usd_path: Path
    usd_sha256: str


BETA_20261103 = HandProfile(
    name="beta_20261103",
    revision="20261103",
    schema="unitree_dex5s_sysid_v2",
    dynamics_model="stribeck",
    parameters_path=ASSETS / "dex5s_sysid_v2.json",
    usd_path=_BETA / "dex5s_right_hand.usd",
    usd_sha256=BETA_20261103_USD_SHA256,
)
