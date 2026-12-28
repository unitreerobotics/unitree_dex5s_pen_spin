"""Load the pen-spin dataset in canonical group and manifest order."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MotionClip:
    clip_id: str  # Group-qualified identifier shared with starts.json
    path: Path
    sha256: str


@dataclass(frozen=True)
class MotionDataset:
    clips: tuple[MotionClip, ...]
    frame_dt: float


def _manifest(path: Path, schema: str, fields: set[str]) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular manifest at {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read {path}") from error
    if not isinstance(doc, dict) or doc.get("schema") != schema:
        raise ValueError(f"{path} requires schema {schema}")
    keys = doc.keys() - {"schema"}
    if keys != fields:
        raise ValueError(f"Unexpected or missing fields in {path}: {sorted(keys ^ fields)}")
    return doc


def _safe_id(name: object) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and not any(c in name for c in "/\\\0")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group(folder: Path, verify: bool) -> tuple[float, list[MotionClip]]:
    fields = {"group_id", "group_name", "frame_dt", "clip_count", "clips"}
    doc = _manifest(folder / "index.json", "dex5s_pen_clips:1", fields)
    if doc["group_id"] != folder.name or not _safe_id(folder.name):
        raise ValueError(f"Invalid group ID for {folder}")
    if not isinstance(doc["group_name"], str) or not doc["group_name"]:
        raise ValueError(f"Missing group name in {folder}")
    dt = doc["frame_dt"]
    if type(dt) not in (int, float) or not 0 < dt < math.inf:
        raise ValueError(f"Invalid frame_dt in {folder}")
    rows = doc["clips"]
    if (
        not isinstance(rows, list)
        or not rows
        or type(doc["clip_count"]) is not int
        or len(rows) != doc["clip_count"]
    ):
        raise ValueError(f"Invalid clip count in {folder}")

    # Consume each indexed clip exactly once.
    remaining = set()
    for entry in folder.iterdir():
        if entry.is_symlink():
            raise ValueError(f"Symlinks are not supported in the dataset: {entry}")
        if entry.is_file() and entry.suffix == ".npz":
            remaining.add(entry.name)
    clips = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"file", "clip_id", "sha256"}:
            raise ValueError(f"Invalid clip entry in {folder}")
        key = row["clip_id"]
        filename = f"{key}.npz"
        if not _safe_id(key) or row["file"] != filename or filename not in remaining:
            raise ValueError(f"Missing, duplicate or invalid clip {key!r} in {folder}")
        remaining.remove(filename)
        path = folder / filename
        digest = row["sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid SHA-256 for {path}")
        if verify and _sha256_file(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
        clips.append(MotionClip(f"{folder.name}/{key}", path, digest))
    if remaining:
        raise ValueError(f"Unindexed files in {folder}: {sorted(remaining)}")
    return float(dt), clips


def load_dataset(
    recipe_path: str | Path, *, root: str | Path | None = None, verify: bool = True
) -> MotionDataset:
    """Read the ten clips in the order used by the pen-spin start library."""
    path = Path(recipe_path).expanduser()
    recipe = _manifest(path, "dex5s_pen_recipe:1", {"groups"})
    if recipe["groups"] != ["pen_spin"]:
        raise ValueError("Expected the pen_spin motion group")
    directory = path.parent if root is None else Path(root).expanduser()
    folder = directory / "pen_spin"
    if directory.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Invalid pen-spin dataset directory {folder}")
    dt, clips = _group(folder, verify)
    if dt != 0.02 or len(clips) != 10:
        raise ValueError("Expected ten pen-spin clips at 50 Hz")
    return MotionDataset(tuple(clips), dt)
