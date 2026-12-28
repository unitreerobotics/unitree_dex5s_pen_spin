# SPDX-License-Identifier: BSD-3-Clause
"""RGB-D RealSense pipeline management and camera-to-palm calibration loading."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class StreamSpec:
    """Fixed capture parameters expected by the 5D pen pose observer."""

    width: int = 640
    height: int = 480
    fps: int = 30
    warmup_count: int = 45
    depth_unit_m: float = 1e-3


DEFAULT_STREAM_SPEC = StreamSpec()


@dataclass(frozen=True)
class CalibrationRecord:
    """Validated extrinsic and optional intrinsic parameters for one camera."""

    serial: str
    palm_from_color: np.ndarray
    camera_matrix: np.ndarray | None

    @classmethod
    def from_mapping(cls, raw: object) -> CalibrationRecord:
        if not isinstance(raw, dict):
            raise ValueError("Calibration JSON root must be an object.")
        serial = raw.get("serial")
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError("Calibration JSON requires a non-empty string 'serial'.")
        if "T_palm_color_m" not in raw:
            raise ValueError("Calibration JSON is missing required field 'T_palm_color_m'.")

        mat = _parse_se3(raw["T_palm_color_m"], field="T_palm_color_m")
        intr = None
        if "K" in raw:
            intr = _parse_camera_matrix(raw["K"])
        return cls(serial=serial, palm_from_color=mat, camera_matrix=intr)


def _parse_se3(value: object, *, field: str) -> np.ndarray:
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError(f"Field '{field}' must be a finite 4x4 homogeneous matrix.")
    if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError(f"Field '{field}' must have bottom row [0, 0, 0, 1].")
    rot = mat[:3, :3]
    ortho_err = rot @ rot.T - np.eye(3, dtype=np.float64)
    if not np.all(np.abs(ortho_err) <= 1e-5) or not np.isclose(np.linalg.det(rot), 1.0):
        raise ValueError(f"Field '{field}' rotation block is not a proper SO(3) matrix.")
    return mat


def _parse_camera_matrix(value: object) -> np.ndarray:
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        raise ValueError("Calibration matrix 'K' must be a finite 3x3 array.")
    return mat


def _resolve_device_serial(rs_mod, requested: str | None) -> str:
    if requested is not None:
        return requested
    found = list(rs_mod.context().query_devices())
    count = len(found)
    if count == 0:
        raise RuntimeError("No RealSense camera detected on USB.")
    if count > 1:
        raise ValueError(
            f"Found {count} RealSense cameras; pass --serial to disambiguate."
        )
    return found[0].get_info(rs_mod.camera_info.serial_number)


def _build_pipeline_config(rs_mod, serial: str, spec: StreamSpec):
    cfg = rs_mod.config()
    cfg.enable_device(serial)
    streams = (
        (rs_mod.stream.color, rs_mod.format.rgb8),
        (rs_mod.stream.depth, rs_mod.format.z16),
    )
    for stream_kind, pixel_format in streams:
        cfg.enable_stream(stream_kind, spec.width, spec.height, pixel_format, spec.fps)
    return cfg


def _extract_verified_intrinsics(
    rs_mod,
    active_profile,
    expected_serial: str,
    spec: StreamSpec,
) -> tuple[object, np.ndarray]:
    dev = active_profile.get_device()
    actual_serial = dev.get_info(rs_mod.camera_info.serial_number)
    if actual_serial != expected_serial:
        raise ValueError(
            f"Active RealSense serial {actual_serial!r} does not match {expected_serial!r}."
        )
    color_intr = (
        active_profile.get_stream(rs_mod.stream.color)
        .as_video_stream_profile()
        .intrinsics
    )
    scale_m = dev.first_depth_sensor().get_depth_scale()
    if np.any(color_intr.coeffs) or not np.isclose(scale_m, spec.depth_unit_m):
        raise ValueError(
            "Camera profile must provide undistorted color frames and 1 mm depth units."
        )
    cam_matrix = np.array(
        [
            [color_intr.fx, 0.0, color_intr.ppx],
            [0.0, color_intr.fy, color_intr.ppy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(cam_matrix)) or color_intr.fx <= 0.0 or color_intr.fy <= 0.0:
        raise ValueError("Color camera intrinsics contain non-positive or non-finite values.")
    return dev, cam_matrix


def _apply_sensor_options(rs_mod, dev) -> None:
    option_names = ("global_time_enabled", "frames_queue_size")
    options = [getattr(rs_mod.option, name, None) for name in option_names]
    for sensor in dev.query_sensors():
        for opt in options:
            if opt is not None and sensor.supports(opt):
                sensor.set_option(opt, 1)


@contextmanager
def rgbd_stream(
    serial: str | None = None,
    expected_K: np.ndarray | None = None,
) -> Iterator[tuple[object, str, np.ndarray]]:
    """Open an aligned-ready RealSense RGB-D pipeline and ensure clean shutdown."""
    import pyrealsense2 as rs_mod

    spec = DEFAULT_STREAM_SPEC
    target_serial = _resolve_device_serial(rs_mod, serial)
    pipeline = rs_mod.pipeline()
    active_profile = pipeline.start(_build_pipeline_config(rs_mod, target_serial, spec))
    try:
        dev, cam_matrix = _extract_verified_intrinsics(
            rs_mod, active_profile, target_serial, spec
        )
        if expected_K is not None and not np.allclose(cam_matrix, expected_K):
            raise ValueError(
                "Measured camera intrinsics do not match the saved calibration matrix."
            )
        _apply_sensor_options(rs_mod, dev)
        for _ in range(spec.warmup_count):
            pipeline.wait_for_frames()
        yield pipeline, target_serial, cam_matrix
    finally:
        pipeline.stop()


def load_calibration(path: str | Path) -> tuple[str, np.ndarray, np.ndarray | None]:
    """Read and validate a JSON palm-to-camera calibration file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    record = CalibrationRecord.from_mapping(data)
    return record.serial, record.palm_from_color, record.camera_matrix
