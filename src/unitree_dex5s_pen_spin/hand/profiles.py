"""Bind the Dex5s right hand to its measured parameters and pinned geometry."""

from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
_HAND_DIR = ASSETS / "resources/dex5s_right"

DEX5S_RIGHT_USD_SHA256 = "c1f1ad036fc641be49c5e4161d3d2f82ed47853f2d1d2cdcab68e98804571a92"


@dataclass(frozen=True)
class HandProfile:
    name: str
    revision: str
    schema: str
    dynamics_model: str
    parameters_path: Path
    usd_path: Path
    usd_sha256: str


PRODUCTION_DEX5S = HandProfile(
    name="dex5s_production",
    revision="production_palm_split",
    schema="unitree_dex5s_sysid_v2",
    dynamics_model="stribeck",
    parameters_path=ASSETS / "dex5s_sysid_v2.json",
    usd_path=_HAND_DIR / "dex5s_right_hand.usd",
    usd_sha256=DEX5S_RIGHT_USD_SHA256,
)
