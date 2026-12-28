import json
import sys
import types
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from unitree_dex5s_pen_spin.fp5d.camera import load_calibration, rgbd_stream

K = np.array(
    [
        [600.0, 0.0, 320.0],
        [0.0, 600.0, 240.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def sample_calibration(serial="cam-1", translation=(0.01, -0.02, 0.03), include_K=True):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [10.0, -20.0, 30.0], degrees=True).as_matrix()
    T[:3, 3] = translation
    data = {
        "serial": serial,
        "T_palm_color_m": T.tolist(),
    }
    if include_K:
        data["K"] = K.tolist()
    return data


def test_load_calibration_round_trip(tmp_path):
    target = tmp_path / "dex5s_palm_color.json"
    payload = sample_calibration("cam-1", translation=(0.02, 0.03, -0.04))
    target.write_text(json.dumps(payload))

    serial, T, K_loaded = load_calibration(target)
    assert serial == "cam-1"
    np.testing.assert_allclose(T[:3, 3], [0.02, 0.03, -0.04])
    np.testing.assert_allclose(K_loaded, K)


def test_load_calibration_without_intrinsics(tmp_path):
    target = tmp_path / "dex5s_palm_color.json"
    target.write_text(json.dumps(sample_calibration("cam-2", include_K=False)))

    serial, T, K_loaded = load_calibration(target)
    assert serial == "cam-2"
    assert T.shape == (4, 4)
    assert K_loaded is None


def test_load_calibration_rejects_invalid_matrix(tmp_path):
    target = tmp_path / "dex5s_palm_color.json"
    valid = np.asarray(sample_calibration()["T_palm_color_m"])
    reflection = valid.copy()
    reflection[:3, :3] = np.diag([-1.0, 1.0, 1.0]) @ reflection[:3, :3]
    nan_translation = valid.copy()
    nan_translation[0, 3] = np.nan

    for bad_matrix in (valid[:3].tolist(), reflection.tolist(), nan_translation.tolist()):
        bad = sample_calibration("bad")
        bad["T_palm_color_m"] = bad_matrix
        target.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_calibration(target)


def test_load_calibration_rejects_missing_fields(tmp_path):
    target = tmp_path / "dex5s_palm_color.json"
    for payload in (
        {"T_palm_color_m": np.eye(4).tolist()},
        {"serial": "", "T_palm_color_m": np.eye(4).tolist()},
        {"serial": "cam-1"},
    ):
        target.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            load_calibration(target)


def install_fake_realsense(
    monkeypatch,
    active_serial="cam-1",
    intrinsics=(600.0, 600.0, 320.0, 240.0),
):
    fx, fy, ppx, ppy = intrinsics
    rs = types.ModuleType("pyrealsense2")
    rs.camera_info = types.SimpleNamespace(serial_number="serial")
    rs.stream = types.SimpleNamespace(color="color", depth="depth")
    rs.format = types.SimpleNamespace(rgb8="rgb8", z16="z16")
    rs.option = types.SimpleNamespace(global_time_enabled="global_time")
    intr = types.SimpleNamespace(fx=fx, fy=fy, ppx=ppx, ppy=ppy, coeffs=np.zeros(5))
    color_profile = types.SimpleNamespace(
        as_video_stream_profile=lambda: types.SimpleNamespace(intrinsics=intr)
    )
    device = Mock()
    device.get_info.return_value = active_serial
    device.first_depth_sensor.return_value.get_depth_scale.return_value = 0.001
    device.query_sensors.return_value = []
    profile = Mock()
    profile.get_device.return_value = device
    profile.get_stream.return_value = color_profile
    pipe = Mock()
    pipe.start.return_value = profile
    rs.pipeline = Mock(return_value=pipe)
    rs.config = Mock(return_value=Mock())
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    return pipe


def test_rgbd_stream_stops_on_mismatched_serial(monkeypatch):
    pipe = install_fake_realsense(monkeypatch, active_serial="other")
    with pytest.raises(ValueError, match="serial"):
        with rgbd_stream("cam-1"):
            pass
    pipe.stop.assert_called_once()


def test_rgbd_stream_stops_on_mismatched_intrinsics(monkeypatch):
    pipe = install_fake_realsense(monkeypatch, active_serial="cam-1")
    expected_K = K.copy()
    expected_K[0, 0] = 601.0
    with pytest.raises(ValueError, match="intrinsics"):
        with rgbd_stream("cam-1", expected_K=expected_K):
            pass
    pipe.stop.assert_called_once()


def test_rgbd_stream_yields_active_profile_and_stops(monkeypatch):
    pipe = install_fake_realsense(monkeypatch, active_serial="cam-1")
    with rgbd_stream("cam-1", expected_K=K) as (active_pipe, serial, active_K):
        assert active_pipe is pipe
        assert serial == "cam-1"
        np.testing.assert_allclose(active_K, K)
    assert pipe.wait_for_frames.call_count == 45
    pipe.stop.assert_called_once()
