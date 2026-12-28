# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the camera pipeline and wire format without a device or GPU."""

from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

try:
    pytest.importorskip("cv2")
    HAVE_CV2 = True
except pytest.skip.Exception:
    HAVE_CV2 = False
pytestmark = pytest.mark.skipif(not HAVE_CV2, reason="OpenCV (cv2) is not installed")

if HAVE_CV2:
    from unitree_dex5s_pen_spin.fp5d.observer import Observer
    from unitree_dex5s_pen_spin.fp5d.poses import PoseReceiver, reference_pose


def test_axis_transport_and_isolated_jump():
    transform = np.array([[0, 0, -1, 0.4], [0, 1, 0, 0.1], [1, 0, 0, 0], [0, 0, 0, 1.0]])
    observer = Observer(transform, "clip_002")
    pen = np.eye(4)
    pen[2, 3] = 0.4
    spike = pen.copy()
    spike[:3, :3] = np.diag([-1, 1, -1])
    spike[2, 3] += 0.02
    first = observer.push(0, 10.0, pen)
    assert first["timestamp"] == 10.0 and first["valid"]
    np.testing.assert_allclose(first["pen"]["position"], [0, 0.1, 0])
    np.testing.assert_allclose(observer.camera_pose, pen)
    for i, sample in enumerate([spike, pen, None, pen]):
        stamp = 10 + (i + 1) / 30
        msg = observer.push(i + 1, stamp, sample)
        assert msg["timestamp"] == stamp
        if sample is None:
            assert not msg["valid"] and "pen" not in msg
            assert observer.camera_pose is None
        else:
            assert msg["valid"]
            expected_position = [-0.02, 0.1, 0] if i == 0 else [0, 0.1, 0]
            np.testing.assert_allclose(msg["pen"]["position"], expected_position)
            axis = Rotation.from_quat(np.roll(msg["pen"]["quaternion"], -1)).as_matrix()[:, 0]
            np.testing.assert_allclose(axis, [-1, 0, 0], atol=1e-7)
            np.testing.assert_allclose(observer.camera_pose, sample)
    msg = observer.push(5, 11.0, spike)
    assert msg["timestamp"] == 11.0 and msg["valid"]
    np.testing.assert_allclose(msg["pen"]["position"], [-0.02, 0.1, 0])
    gap = observer.push(7, 11.07, pen)
    assert gap["timestamp"] == 11.07 and gap["valid"]
    np.testing.assert_allclose(gap["pen"]["position"], [0, 0.1, 0])

    big = pen.copy()
    big[2, 3] += 0.05
    msg = observer.push(8, 12.0, pen)
    assert msg["timestamp"] == 12.0 and msg["valid"]
    rejected = observer.push(9, 12.02, big)
    assert rejected["timestamp"] == 12.02
    assert not rejected["valid"] and "pen" not in rejected
    assert observer.camera_pose is None
    resumed = observer.push(10, 12.04, pen)
    assert resumed["timestamp"] == 12.04 and resumed["valid"]
    np.testing.assert_allclose(resumed["pen"]["position"], [0, 0.1, 0])
    np.testing.assert_allclose(observer.camera_pose, pen)
    rejected = observer.push(11, 12.06, big)
    assert rejected["timestamp"] == 12.06 and not rejected["valid"]
    confirmed = observer.push(12, 12.08, big)
    assert confirmed["timestamp"] == 12.08 and confirmed["valid"]
    np.testing.assert_allclose(confirmed["pen"]["position"], [-0.05, 0.1, 0])
    np.testing.assert_allclose(observer.camera_pose, big)


def test_receiver_checks_frame_order_and_acquisition_age(monkeypatch):
    clock = Mock()
    monkeypatch.setattr("unitree_dex5s_pen_spin.fp5d.poses.time", clock)
    msg = {
        "frame": "palm_link",
        "clip": "clip_002",
        "quaternion_order": "wxyz",
        "timestamp": 10.0,
        "valid": True,
        "pen": {"position": [0.01, 0.02, 0.03], "quaternion": [1, 0, 0, 1]},
    }
    with closing(PoseReceiver("inproc://fp5d_test", "clip_002")) as receiver:
        clock.time.return_value, clock.monotonic.return_value = 10.1, 1.0
        for change in (
            {"clip": "clip_001"},
            {"frame": "camera"},
            {"quaternion_order": "xyzw"},
            {"timestamp": 9.59},
            {"timestamp": 10.2},
            {"timestamp": np.nan},
            {"pen": {"position": [0, 0, 0], "quaternion": [0] * 4}},
        ):
            with pytest.raises(ValueError):
                receiver._update(msg | change, 10.1, 1.0)
        assert receiver.latest() is None
        receiver._update(msg, 10.1, 1.0)
        receiver._update(msg | {"valid": False, "timestamp": 10.05}, 10.1, 1.0)
        receiver._update(msg | {"timestamp": 9.99}, 10.1, 1.0)
        assert receiver.timestamp == 10.0
        np.testing.assert_allclose(receiver.latest(), [0.01, 0.02, 0.03, 0, 0, 2**-0.5, 2**-0.5])
        clock.time.return_value = 10.501
        assert receiver.latest() is None
        clock.time.return_value, clock.monotonic.return_value = 10.11, 1.51
        assert receiver.latest() is None


def test_reference_clip():
    pose = reference_pose("clip_002")
    np.testing.assert_allclose(pose[:3], [0.02811332, 0.09925046, 0.0702207], atol=1e-7)
    with pytest.raises(ValueError):
        reference_pose("clip_003")
    with pytest.raises(ValueError):
        reference_pose("clip_002", -1)


def test_launcher_shares_clip_calibration_and_age(tmp_path):
    import os
    import subprocess

    from unitree_dex5s_pen_spin.rl.policy import ROOT

    interpreter = tmp_path / "python"
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    interpreter.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        FP5D_PYTHON=str(interpreter),
        FP_ROOT=str(tmp_path / "fp"),
        SAM_ROOT=str(tmp_path / "sam"),
    )
    env.pop("PEN_MESH", None)
    env.pop("FP5D_CALIBRATION", None)

    def args(mode):
        return subprocess.check_output([ROOT / "scripts/fp5d.sh", mode], text=True, env=env).splitlines()

    def option(argv, name):
        return argv[argv.index(name) + 1]

    observe, check, play = map(args, ("observe", "check", "play"))
    assert option(observe, "--calibration") == str(
        ROOT / "src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json"
    )
    env["FP5D_CALIBRATION"] = str(tmp_path / "custom_cal.json")
    assert option(args("observe"), "--calibration") == env["FP5D_CALIBRATION"]
    assert option(observe, "--clip") == option(check, "--clip") == option(play, "--clip") == "clip_002"
    assert option(check, "--pose-max-age") == option(play, "--pose-max-age") == "0.50"
    assert "--mesh" not in observe
    env["PEN_MESH"] = str(tmp_path / "pen.ply")
    assert option(args("observe"), "--mesh") == env["PEN_MESH"]
    assert (
        option(check, "--pose-endpoint")
        == option(play, "--pose-endpoint")
        == ("tcp://127.0.0.1:" + option(observe, "--port"))
    )
    assert option(play, "--checkpoint") == "checkpoints/ref_model.pt"


@pytest.mark.parametrize("diameter", [16, 18])
def test_cylinder_retry_checks_axis_and_depth(diameter):
    from unitree_dex5s_pen_spin.fp5d.observer import cylinder_pose

    rgb = np.zeros((20, 260, 3), np.uint8)
    depth = np.full((20, 260), 600, np.uint16)
    mask = np.zeros_like(depth, bool)
    mask[5:15, 5:255] = True
    K = np.array([[600, 0, 130], [0, 600, 10], [0, 0, 1]])
    good = np.eye(4)
    good[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    good[2, 3] = (600 + diameter / 2) / 1000
    wrong_axis = np.eye(4)
    wrong_axis[2, 3] = good[2, 3]
    far = good.copy()
    far[2, 3] += 0.11
    estimator = Mock()
    estimator.register.side_effect = [
        Mock(pose=p) for p in (good, wrong_axis, good, far, far)
    ]
    args = estimator, rgb, depth, K, mask, diameter
    assert cylinder_pose(*args)[2] == "FP"
    assert estimator.register.call_count == 1
    assert estimator.register.call_args.kwargs == {"n_hypotheses": 42, "n_refine": 4}
    np.testing.assert_allclose(estimator.register.call_args.args[0][1], depth * 0.001)
    raw, pose, status = cylinder_pose(*args)
    assert status == "Retry"
    np.testing.assert_allclose(raw, wrong_axis)
    np.testing.assert_allclose(pose, good)
    np.testing.assert_allclose(estimator.register.call_args.args[0][1], depth * mask * 0.001)
    assert cylinder_pose(*args)[1:] == (None, "Rejected")


def test_camera_preview_matches_publisher_without_calibration():
    camera = Observer(None, None)
    publisher = Observer(np.eye(4), "clip_002")
    for i, z in enumerate([0.57, 0.60, 0.57, None, 0.58]):
        pose = None if z is None else np.eye(4)
        if pose is not None:
            pose[2, 3] = z
        assert camera.push(i, i, pose) is None
        msg = publisher.push(i, i, pose)
        assert msg["timestamp"] == i
        if pose is None:
            assert not msg["valid"] and "pen" not in msg
            assert camera.camera_pose is None
            assert publisher.camera_pose is None
        else:
            assert msg["valid"]
            np.testing.assert_allclose(camera.camera_pose, pose, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(publisher.camera_pose, pose, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(
                camera.camera_pose[:3, 3], msg["pen"]["position"], atol=0.0, rtol=0.0
            )
            assert camera.camera_pose[2, 3] == z


def test_cylinder_does_not_delay_or_republish_after_camera_skips():
    observer = Observer(np.eye(4), "clip_002")
    pose = np.eye(4)
    pose[2, 3] = 0.57
    stamps = []
    for i in [1, 4, 6, 7, 8, 9, 11]:
        msg = observer.cylinder(i, i / 30, pose)
        assert msg["timestamp"] == i / 30
        assert msg["valid"]
        np.testing.assert_allclose(msg["pen"]["position"], [0, 0, 0.57])
        np.testing.assert_allclose(observer.camera_pose, pose)
        stamps.append(round(msg["timestamp"] * 30))
    assert stamps == [1, 4, 6, 7, 8, 9, 11]
    msg = observer.cylinder(13, 13 / 30, None)
    assert msg["timestamp"] == 13 / 30
    assert not msg["valid"]
    assert observer.camera_pose is None
