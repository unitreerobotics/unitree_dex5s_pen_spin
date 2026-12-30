# SPDX-License-Identifier: BSD-3-Clause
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
    from unitree_dex5s_pen_spin.fp5d.preview import preview
    from unitree_dex5s_pen_spin.fp5d.segmentation import OrangePen
    from unitree_dex5s_pen_spin.fp5d.selection import geometry


@pytest.mark.parametrize("vertical", [False, True])
def test_cylinder_geometry_and_preview(vertical):
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 600, np.uint16)
    rgb[230:250, 195:445] = 240
    rgb[230:250, 195:235] = [55, 160, 225]
    rgb[230:250, 405:445] = [230, 185, 175]
    rgb[230:250, 310:330] = 25
    if vertical:
        rgb = np.pad(np.rot90(rgb[:, 80:560]), ((0, 0), (80, 80), (0, 0)))
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    m = rgb.any(axis=2)
    assert geometry(depth, K, m, True) is not None
    assert geometry(np.zeros_like(depth), K, m, True) is None
    image = preview(rgb, depth, K, m, None, "cylinder", "Init")
    assert image.shape == (576, 968, 3)


def test_orange_caps_enter_view_and_reinitialize_once():
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[232:248, 230:410] = (255, 125, 0)
    depth = np.full(rgb.shape[:2], 600, np.uint16)
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    pose = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0.6], [0, 0, 0, 1]])
    initial = pose.copy()
    initial[0, 3] = 0.21
    predictor = Mock()
    tracker = OrangePen(predictor, Mock(side_effect=[initial, pose]))
    tracker.update(rgb, depth, K)
    assert tracker.partial
    logits = Scores((1, 1, 480, 640))
    logits.fill(-1)
    logits[0, 0, 232:248, 230:410] = 1
    predictor.track.return_value = ([1], logits)
    m, status = tracker.update(rgb, depth, K)
    assert not tracker.partial and status == "Init"
    assert m[240, 213] and m[240, 427] and m[240, 320] and not m[210, 320]
    assert tracker.update(rgb, depth, K)[1] == "SAM"
    assert predictor.load_first_frame.call_count == 2
    logits.fill(-1)
    assert tracker.update(rgb * 0, depth, K) == (None, "No seed")
    tracker.locate = Mock(return_value=pose)
    assert tracker.update(rgb, depth, K)[1] == "Init"


class Scores(np.ndarray):
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def test_registration_mask_preserves_sam_and_falls_back_at_450():
    from unitree_dex5s_pen_spin.fp5d.segmentation import registration_mask

    rgb = np.zeros((20, 50, 3), np.uint8)
    rgb[:, :30] = (255, 125, 0)
    depth = np.full((20, 50), 500, np.uint16)
    mask = np.ones_like(depth, bool)
    shaft, mode = registration_mask("orange", rgb, depth, mask)
    assert mode == "Shaft" and shaft.sum() == 600
    assert registration_mask("cylinder", rgb, depth, mask)[0].sum() == 1000
    depth[:5, :30] = 900
    depth[0, 40] = 0
    full, mode = registration_mask("orange", rgb, depth, mask)
    assert mode == "Whole pen" and full.sum() == 999 and mask.all()


def test_selection_recovers_from_empty_mask_without_color_classification():
    from unitree_dex5s_pen_spin.fp5d.selection import SelectedCylinder

    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    depth = np.full((480, 640), 600, np.uint16)
    mask = np.zeros_like(depth, bool)
    mask[230:250, 195:445] = True
    rgb = np.zeros((480, 640, 3), np.uint8)
    sam = Mock()
    sam.condition_state = {
        "output_dict": {
            "non_cond_frame_outputs": {1: object()},
            "cond_frame_outputs": {0: "seed"},
        }
    }
    logits = mask.astype(float)[None, None].view(Scores)
    sam.track.return_value = ([1], logits * 0)
    tracker = SelectedCylinder(sam)
    assert tracker.update(rgb, depth, K)[0] is None
    assert not sam.track.called
    assert tracker.start(rgb, depth, K, mask)
    assert tracker.update(rgb, depth, K)[0] is None
    assert sam.track.call_count == 2
    assert sam.condition_state["output_dict"]["cond_frame_outputs"] == {0: "seed"}
    assert not sam.condition_state["output_dict"]["non_cond_frame_outputs"]
    for _ in range(8):
        assert tracker.update(rgb, depth, K)[0] is None
    sam.track.return_value = ([1], logits)
    recovered, status = tracker.update(255 - rgb, depth, K)
    assert status.startswith("Recovered")
    np.testing.assert_array_equal(mask, recovered)
    sam.track.side_effect = [([1], logits * 0), ([1], logits)]
    assert tracker.update(rgb, depth, K)[1].startswith("Recovered")
    tracker.reset()
    assert tracker.update(rgb, depth, K)[0] is None


def test_prompt_coordinates_match_visible_rgb_only():
    from unitree_dex5s_pen_spin.fp5d.preview import RGB_TOP, rgb_point

    assert rgb_point(0, RGB_TOP) == (0, 0)
    assert rgb_point(639, RGB_TOP + 479) == (639, 479)
    for x, y in [(12, 8), (640, 50), (675, 410), (300, RGB_TOP + 480)]:
        assert rgb_point(x, y) is None


def test_confirm_clicks_on_frozen_frame(monkeypatch):
    import cv2 as cv

    from unitree_dex5s_pen_spin.fp5d.selection import SelectedCylinder

    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[230:250, 195:445] = 240
    rgb[230:250, 195:235] = [55, 160, 225]
    rgb[230:250, 405:445] = [230, 185, 175]
    mask = rgb.any(axis=2)
    depth = np.full(mask.shape, 600, np.uint16)
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    sam = Mock()
    sam.add_new_prompt.return_value = (
        0,
        [1],
        mask.astype(float)[None, None].view(Scores),
    )
    monkeypatch.setattr(cv, "imshow", Mock())
    monkeypatch.setattr(cv, "waitKey", lambda _: 13)
    monkeypatch.setattr(cv, "getWindowProperty", lambda *_: 1)
    tracker = SelectedCylinder(sam)
    assert tracker.choose("test", rgb, depth, K, [((210, 240), 1), ((300, 100), 0)])
    np.testing.assert_array_equal(sam.add_new_prompt.call_args.kwargs["labels"], [1, 0])
    np.testing.assert_array_equal(sam.add_new_mask.call_args.kwargs["mask"], mask)
    assert tracker.target is not None
    assert cv.imshow.call_args.args[1].shape == (576, 968, 3)


@pytest.mark.parametrize("kind, diameter", [("black-ring", 18), ("pink-ends", 16)])
def test_wrapped_cylinder_mesh(kind, diameter):
    import trimesh

    from unitree_dex5s_pen_spin.fp5d.selection import cylinder_mesh

    mesh = trimesh.load(cylinder_mesh(kind), process=False)
    assert mesh.is_volume
    np.testing.assert_allclose(
        mesh.extents * 1000, [diameter, diameter, 250], atol=1e-4
    )
    np.testing.assert_allclose(mesh.centroid, 0, atol=1e-7)
    radii = np.linalg.norm(mesh.vertices[:, :2], axis=1) * 1000
    np.testing.assert_allclose(radii[radii > 0], diameter / 2, atol=1e-4)


def _cylinder_scene():
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 600, np.uint16)
    mask = np.zeros(depth.shape, bool)
    mask[235:245, 315:325] = True
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    pose = np.eye(4)
    pose[2, 3] = 0.6
    drifted = pose.copy()
    drifted[0, 3] = 1.0
    return rgb, depth, mask, K, pose, drifted


def test_cylinder_pose_track_skips_register():
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose, _ = _cylinder_scene()
    estimator = Mock()
    estimator.track.return_value = Mock(pose=pose)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True
    )
    assert status == "Track"
    np.testing.assert_array_equal(raw, pose)
    np.testing.assert_array_equal(final, pose)
    estimator.track.assert_called_once()
    args, kwargs = estimator.track.call_args
    assert kwargs == {"n_refine": 2}
    track_rgb, track_depth, track_K = args[0]
    assert track_rgb is rgb
    np.testing.assert_allclose(track_depth, depth * mask * 0.001)
    np.testing.assert_array_equal(track_K, K)
    assert not estimator.register.called


def test_cylinder_pose_track_rejects_palm_depth_sink():
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose = _axial_scene(-125, 125)
    sunk = pose.copy()
    sunk[2, 3] += 0.006
    estimator = Mock()
    estimator.track.return_value = Mock(pose=sunk)
    estimator.register.return_value = Mock(pose=pose)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True
    )
    assert status == "FP"
    np.testing.assert_array_equal(raw, pose)
    np.testing.assert_array_equal(final, pose)
    assert estimator.track.call_count == 1
    assert estimator.register.call_count == 1


@pytest.mark.parametrize("track_kind", ["drifted", "invalid"])
@pytest.mark.parametrize("status", ["FP", "Retry", "Rejected"])
def test_cylinder_pose_track_falls_back_to_register(track_kind, status):
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose, drifted = _cylinder_scene()
    if track_kind == "drifted":
        track_pose = drifted
    else:
        track_pose = pose.copy()
        track_pose[0, 0] = np.nan
    estimator = Mock()
    estimator.track.return_value = Mock(pose=track_pose)
    if status == "FP":
        register_poses = [pose]
    elif status == "Retry":
        register_poses = [drifted, pose]
    else:
        register_poses = [drifted, drifted]
    estimator.register.side_effect = [Mock(pose=p) for p in register_poses]

    raw, final, mode = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True
    )
    assert mode == status
    assert estimator.track.call_count == 1
    assert estimator.register.call_count == len(register_poses)
    if status == "FP":
        np.testing.assert_array_equal(raw, pose)
        np.testing.assert_array_equal(final, pose)
    elif status == "Retry":
        np.testing.assert_array_equal(raw, drifted)
        np.testing.assert_array_equal(final, pose)
    else:
        np.testing.assert_array_equal(raw, drifted)
        assert final is None


def _axial_scene(x_lo, x_hi, diameter=18):
    rgb = np.zeros((20, 260, 3), np.uint8)
    depth = np.full((20, 260), 600, np.uint16)
    mask = np.zeros(depth.shape, bool)
    mask[5:15, 130 + x_lo : 130 + x_hi] = True
    K = np.array([[600, 0, 130], [0, 600, 10], [0, 0, 1]], float)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pose[2, 3] = (600 + diameter / 2) / 1000
    return rgb, depth, mask, K, pose


def _axial_drift(pose, mm):
    shifted = pose.copy()
    shifted[0, 3] += mm / 1000
    return shifted


@pytest.mark.parametrize(
    "span, drift_mm",
    [((-125, 125), 30.0), ((-110, 110), 20.0)],
    ids=["overhang", "centeredness"],
)
def test_cylinder_pose_track_rejects_axial_drift_and_registers(span, drift_mm):
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose = _axial_scene(*span)
    drifted = _axial_drift(pose, drift_mm)
    estimator = Mock()
    estimator.track.return_value = Mock(pose=drifted)
    estimator.register.return_value = Mock(pose=pose)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True
    )
    assert status == "FP"
    np.testing.assert_array_equal(raw, pose)
    np.testing.assert_array_equal(final, pose)
    assert estimator.track.call_count == 1
    assert estimator.register.call_count == 1


def test_cylinder_pose_track_accepts_occluded_end_without_recentering():
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose = _axial_scene(0, 110)
    estimator = Mock()
    estimator.track.return_value = Mock(pose=pose)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True
    )
    assert status == "Track"
    np.testing.assert_array_equal(raw, pose)
    np.testing.assert_array_equal(final, pose)
    assert not estimator.register.called


@pytest.mark.parametrize(
    "span, drift_mm",
    [((-125, 125), 30.0), ((-110, 110), 20.0)],
    ids=["overhang", "centeredness"],
)
def test_cylinder_pose_register_uses_radial_support_and_track_rejects_axial_drift(
    span, drift_mm
):
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose = _axial_scene(*span)
    drifted = _axial_drift(pose, drift_mm)
    estimator = Mock()
    estimator.register.return_value = Mock(pose=drifted)
    estimator.track.return_value = Mock(pose=drifted)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=False
    )
    assert status == "FP"
    np.testing.assert_array_equal(raw, drifted)
    np.testing.assert_array_equal(final, drifted)
    assert estimator.register.call_count == 1
    assert not estimator.track.called

    estimator.reset_mock()
    estimator.register.return_value = Mock(pose=pose)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True
    )
    assert status == "FP"
    np.testing.assert_array_equal(raw, pose)
    np.testing.assert_array_equal(final, pose)
    assert estimator.track.call_count == 1
    assert estimator.register.call_count == 1


def test_normalize_frame_timestamp():
    from unitree_dex5s_pen_spin.fp5d.observer import (
        MAX_CLOCK_OFFSET_S,
        normalize_frame_timestamp,
    )

    now = 1000.0
    assert normalize_frame_timestamp((now - 0.2) * 1000, now) == pytest.approx(now - 0.2)
    assert normalize_frame_timestamp((now + 0.12) * 1000, now) == now
    for stamp_ms in (np.nan, np.inf, -np.inf):
        with pytest.raises(RuntimeError):
            normalize_frame_timestamp(stamp_ms, now)
    for offset in (MAX_CLOCK_OFFSET_S + 0.01, -(MAX_CLOCK_OFFSET_S + 0.01)):
        with pytest.raises(RuntimeError):
            normalize_frame_timestamp((now + offset) * 1000, now)


def test_cylinder_pose_track_refine_zero_uses_register():
    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, depth, mask, K, pose, _ = _cylinder_scene()
    estimator = Mock()
    estimator.register.return_value = Mock(pose=pose)
    raw, final, status = observer.cylinder_pose(
        estimator, rgb, depth, K, mask, 18, tracked=True, track_refine=0
    )
    assert status == "FP"
    np.testing.assert_array_equal(raw, pose)
    np.testing.assert_array_equal(final, pose)
    assert not estimator.track.called
    estimator.register.assert_called_once()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--pen", "cylinder"],
        ["--pen", "cylinder", "--cylinder-type", "auto"],
        ["--pen", "orange", "--cylinder-type", "black-ring"],
    ],
)
def test_cylinder_requires_explicit_profile(monkeypatch, capsys, args):
    from unitree_dex5s_pen_spin.fp5d import observer

    base = [
        "observe",
        "--calibration",
        ".",
        "--mesh",
        ".",
        "--fp-root",
        ".",
        "--sam-root",
        ".",
        "--clip",
        "test",
    ]
    monkeypatch.setattr("sys.argv", base + args)
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    assert ("--cylinder-type" if args else "--pen") in capsys.readouterr().err.split("error:")[-1]


def test_observer_zero_delay_causal_spike_and_mode():
    import json

    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    observer = Observer(np.eye(4), "clip_002")
    pose = np.eye(4)
    pose[2, 3] = 0.57
    msg = observer.push(0, 10.0, pose, "Track")
    assert msg["timestamp"] == 10.0
    assert msg["valid"] and msg["mode"] == "Track"
    assert msg["frame"] == "palm_link" and msg["quaternion_order"] == "wxyz"
    np.testing.assert_allclose(msg["pen"]["position"], [0, 0, 0.57])
    np.testing.assert_allclose(observer.camera_pose, pose)
    assert json.loads(json.dumps(msg, allow_nan=False))["mode"] == "Track"

    spike = pose.copy()
    spike[0, 3] = 0.06
    msg = observer.push(1, 10.0 + 1 / 30, spike, "Track")
    assert not msg["valid"] and msg["mode"] == "Rejected"
    assert "pen" not in msg and observer.camera_pose is None

    msg = observer.push(2, 10.0 + 2 / 30, pose, "Track")
    assert msg["valid"] and msg["mode"] == "Track"

    jump = pose.copy()
    jump[0, 3] = 0.08
    assert not observer.push(3, 10.0 + 3 / 30, jump, "Track")["valid"]
    msg = observer.push(4, 10.0 + 4 / 30, jump, "Track")
    assert msg["valid"]
    np.testing.assert_allclose(msg["pen"]["position"], [0.08, 0, 0.57])

    msg = observer.push(5, 10.0 + 5 / 30, None, "NoMask")
    assert not msg["valid"] and msg["mode"] == "NoMask"
    far = pose.copy()
    far[0, 3] = 0.2
    msg = observer.push(6, 10.0 + 6 / 30, far, "FP")
    assert msg["valid"] and msg["mode"] == "FP"
    np.testing.assert_allclose(msg["pen"]["position"], [0.2, 0, 0.57])

    msg = observer.push(7, 10.5, pose, "Track")
    assert msg["valid"]
    msg = observer.cylinder(8, 10.6, pose)
    assert msg["valid"] and msg["mode"] == "FP"


def test_supported_from_depth_checks_projected_cylinder():
    from scipy.spatial.transform import Rotation

    from unitree_dex5s_pen_spin.fp5d.observer import supported_from_depth

    depth = np.full((480, 640), 600, np.uint16)
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pose[:3, 3] = [0, 0, 0.6]
    assert supported_from_depth(pose, depth, K, 18)
    assert supported_from_depth(pose, depth, K, 16)
    assert not supported_from_depth(None, depth, K, 18)
    assert not supported_from_depth(pose, np.zeros_like(depth), K, 18)
    assert not supported_from_depth(pose, np.full_like(depth, 700), K, 18)
    behind = pose.copy()
    behind[2, 3] = -0.6
    assert not supported_from_depth(behind, depth, K, 18)
    shifted = pose.copy()
    shifted[2, 3] = 0.9
    assert not supported_from_depth(shifted, depth, K, 18)


def test_mid_frame_depth_rejection_re_registers(monkeypatch):
    import sys
    import time
    import types
    from contextlib import contextmanager, nullcontext

    from unitree_dex5s_pen_spin.fp5d import observer

    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 600, np.uint16)
    mask = np.zeros((480, 640), bool)
    mask[230:250, 310:330] = True
    good = np.eye(4)
    good[2, 3] = 0.6
    bad = good.copy()
    bad[2, 3] = 0.9

    estimator = Mock()
    estimator.register.return_value = Mock(pose=good)
    estimator.track.return_value = Mock(pose=bad)

    class ColorFrame:
        def __init__(self, number):
            self.number = number
            self.stamp = time.time() * 1000

        def get_data(self):
            return rgb

        def get_frame_number(self):
            return self.number

        def get_frame_timestamp_domain(self):
            return "system"

        def get_timestamp(self):
            return self.stamp

    class DepthFrame:
        def get_data(self):
            return depth

    class Frameset:
        def __init__(self, number):
            self.color = ColorFrame(number)
            self.depth = DepthFrame()

        def get_color_frame(self):
            return self.color

        def get_depth_frame(self):
            return self.depth

    class Pipe:
        def __init__(self):
            self.frames = [Frameset(1), Frameset(2)]

        def wait_for_frames(self):
            return self.frames.pop(0)

    pipe = Pipe()

    @contextmanager
    def stream(serial, expected_K):
        yield pipe, "cam-1", K

    class Tracker:
        def __init__(self, predictor):
            self.target = None

        def update(self, rgb, depth_mm, K):
            return mask, "SAM"

        def reset(self):
            pass

    class EstimatorContext:
        def __enter__(self):
            return estimator

        def __exit__(self, *exc):
            return False

    rs = types.ModuleType("pyrealsense2")
    rs.stream = types.SimpleNamespace(color="color")
    rs.timestamp_domain = types.SimpleNamespace(global_time="global", system_time="system")
    rs.align = lambda stream: types.SimpleNamespace(process=lambda frames: frames)
    fp = types.ModuleType("foundation_pose_nvidia")
    fp.Estimator = lambda opts, runtime: EstimatorContext()
    fp.EstimatorOptions = lambda *a, **k: Mock()
    fp.RuntimeConfig = lambda *a, **k: Mock()
    fp.Precision = types.SimpleNamespace(FP16=Mock())
    torch = types.ModuleType("torch")
    torch.inference_mode = nullcontext
    torch.autocast = lambda *a, **k: nullcontext()
    torch.bfloat16 = Mock()
    for name, module in (
        ("pyrealsense2", rs),
        ("foundation_pose_nvidia", fp),
        ("torch", torch),
        ("zmq", types.ModuleType("zmq")),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(observer, "rgbd_stream", stream)
    monkeypatch.setattr(observer, "build_predictor", lambda *a: Mock())
    monkeypatch.setattr(observer, "SelectedCylinder", Tracker)
    from unitree_dex5s_pen_spin.fp5d import preview as preview_module

    monkeypatch.setattr(preview_module, "preview", lambda *a, **k: rgb)
    import cv2 as cv

    monkeypatch.setattr(cv, "namedWindow", Mock())
    monkeypatch.setattr(cv, "setMouseCallback", Mock())
    monkeypatch.setattr(cv, "imshow", Mock())
    monkeypatch.setattr(cv, "destroyAllWindows", Mock())
    monkeypatch.setattr(cv, "waitKey", Mock(side_effect=[-1, ord("q")]))
    monkeypatch.setattr(cv, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe",
            "--calibration",
            ".",
            "--clip",
            "clip_002",
            "--fp-root",
            ".",
            "--sam-root",
            ".",
            "--pen",
            "cylinder",
            "--cylinder-type",
            "black-ring",
            "--seed",
            "click",
            "--track-refine",
            "2",
            "--sam-interval",
            "2",
            "--preview-only",
        ],
    )

    observer.main()

    assert estimator.register.call_count == 2
    assert estimator.track.call_count == 1


def test_missing_calibration_exits_cleanly(monkeypatch, capsys, tmp_path):
    from unitree_dex5s_pen_spin.fp5d import observer

    missing = tmp_path / "dex5s_palm_color.json"
    base = [
        "observe",
        "--calibration",
        str(missing),
        "--mesh",
        ".",
        "--fp-root",
        ".",
        "--sam-root",
        ".",
        "--clip",
        "test",
        "--pen",
        "orange",
    ]
    monkeypatch.setattr("sys.argv", base)
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    assert "dex5s_palm_color.example.json" in capsys.readouterr().err


def test_sam_interval_default_and_validation(monkeypatch, capsys):
    from unitree_dex5s_pen_spin.fp5d import observer

    base = [
        "observe",
        "--calibration",
        ".",
        "--mesh",
        ".",
        "--fp-root",
        ".",
        "--sam-root",
        ".",
        "--clip",
        "test",
        "--pen",
        "orange",
    ]
    parsed = observer.build_parser().parse_args(base[1:])
    assert parsed.sam_interval == 1
    assert parsed.track_refine == 0
    monkeypatch.setattr("sys.argv", base + ["--sam-interval", "0"])
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    assert "--sam-interval" in capsys.readouterr().err.split("error:")[-1]


def test_preview_uses_cylinder_geometry_half_length(monkeypatch):
    from scipy.spatial.transform import Rotation

    from unitree_dex5s_pen_spin.fp5d import preview as preview_module
    from unitree_dex5s_pen_spin.fp5d.selection import CYLINDER_GEOMETRY

    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 600, np.uint16)
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pose[:3, 3] = [0.0, 0.0, 0.6]
    recorded = []

    def fake_line(panel, a, b, *args, **kwargs):
        recorded.append((tuple(int(v) for v in a), tuple(int(v) for v in b)))

    monkeypatch.setattr(preview_module.cv, "line", fake_line)
    preview_module.preview(rgb, depth, K, None, pose, "cylinder", "Init")
    assert recorded
    a, b = recorded[0]
    assert abs(b[0] - a[0]) == pytest.approx(250, abs=2)

    monkeypatch.setitem(CYLINDER_GEOMETRY, "long-pen", (400.0, None))
    recorded.clear()
    preview_module.preview(rgb, depth, K, None, pose, "cylinder", "Init", profile="long-pen")
    a, b = recorded[0]
    assert abs(b[0] - a[0]) == pytest.approx(400, abs=2)


def test_preview_server_serves_lazy_jpeg_and_health():
    import json
    import urllib.request

    import cv2 as cv

    from unitree_dex5s_pen_spin.fp5d.preview import PreviewServer

    raw = np.zeros((48, 64, 3), np.uint8)
    raw[:, :32] = [255, 0, 0]  # RGB red
    frame = np.zeros((72, 96, 3), np.uint8)
    frame[:, :48] = [0, 255, 0]  # BGR green

    with PreviewServer(0) as server:
        base = f"http://127.0.0.1:{server.port}"
        with urllib.request.urlopen(base + "/health") as resp:
            assert resp.headers["Content-Type"].startswith("application/json")
            assert json.loads(resp.read()) == {"ok": True, "has_frame": False}
        with pytest.raises(Exception):
            urllib.request.urlopen(base + "/frame.jpg")
        server.update(frame, raw)
        with urllib.request.urlopen(base + "/health") as resp:
            assert json.loads(resp.read()) == {"ok": True, "has_frame": True}
        with urllib.request.urlopen(base + "/frame.jpg") as resp:
            assert resp.headers["Content-Type"] == "image/jpeg"
            frame_bytes = resp.read()
        decoded_frame = cv.imdecode(np.frombuffer(frame_bytes, np.uint8), cv.IMREAD_COLOR)
        assert decoded_frame.shape == frame.shape
        # Lazy cache returns identical bytes while the frame counter is unchanged
        assert server.jpeg("frame") == frame_bytes
        with urllib.request.urlopen(base + "/raw.jpg") as resp:
            assert resp.headers["Content-Type"] == "image/jpeg"
            raw_bytes = resp.read()
        decoded_raw = cv.imdecode(np.frombuffer(raw_bytes, np.uint8), cv.IMREAD_COLOR)
        assert decoded_raw.shape == raw.shape
        assert decoded_raw[0, 0, 2] > 200 and decoded_raw[0, 0, 0] < 40
        with pytest.raises(Exception):
            urllib.request.urlopen(base + "/missing")
    with pytest.raises(Exception):
        urllib.request.urlopen(base + "/health", timeout=0.5)


def _bicolor_scene(blue_on_plus=True):
    blue = (55, 160, 225)
    warm = (230, 185, 175)
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[220:260, 190:240] = warm if blue_on_plus else blue
    rgb[220:260, 400:450] = blue if blue_on_plus else warm
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pose[:3, 3] = [0.0, 0.0, 0.6]
    return rgb, K, pose


def test_color_aligner_locks_flips_holds_and_validates():
    from unitree_dex5s_pen_spin.fp5d.selection import CylinderColorAligner

    for bad in (
        {"offset_m": 0.0},
        {"radius_m": 0.0},
        {"margin": 0.0},
        {"min_pixels": 0},
        {"depth_tol_m": 0.0},
        {"depth_tol_m": -0.01},
        {"depth_tol_m": np.nan},
        {"min_blue": np.nan},
        {"min_blue": np.inf},
    ):
        with pytest.raises(ValueError):
            CylinderColorAligner(**bad)

    # +Z already points to the blue (+X) end: pose is kept
    rgb, K, pose = _bicolor_scene(blue_on_plus=True)
    aligner = CylinderColorAligner()
    assert not aligner.has_lock
    aligned = aligner.align(pose, rgb, K)
    assert aligner.has_lock
    np.testing.assert_allclose(aligned[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(aligned[:3, 3], [0.0, 0.0, 0.6])
    assert np.linalg.det(aligned[:3, :3]) == pytest.approx(1.0)

    # Reversed initial pose (-Z axis) with blue on +X flips +Z onto the blue end
    reversed_pose = pose.copy()
    reversed_pose[:3, :3] = reversed_pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    np.testing.assert_allclose(reversed_pose[:3, 2], [-1.0, 0.0, 0.0], atol=1e-6)
    aligner = CylinderColorAligner()
    aligned = aligner.align(reversed_pose, rgb, K)
    assert aligner.has_lock
    assert aligned.dtype == np.float64 and aligned is not reversed_pose
    np.testing.assert_allclose(aligned[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(aligned[:3, 3], reversed_pose[:3, 3])
    assert np.linalg.det(aligned[:3, :3]) == pytest.approx(1.0)

    # Random 180-degree flips from per-frame register() always return blue +Z
    rng = np.random.default_rng(7)
    aligner = CylinderColorAligner()
    for _ in range(40):
        candidate = pose.copy()
        if rng.random() < 0.5:
            candidate[:3, :3] = candidate[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        out = aligner.align(candidate, rgb, K)
        assert aligner.has_lock
        np.testing.assert_allclose(out[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
        assert np.linalg.det(out[:3, :3]) == pytest.approx(1.0)

    # Occluded, out-of-frame, flat, and saturated frames clear has_lock while
    # holding geometric continuity with the last aligned +Z axis.
    flipped = pose.copy()
    flipped[:3, :3] = flipped[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    aligned_occluded = aligner.align(flipped, np.zeros_like(rgb), K)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned_occluded[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
    aligned_occluded_keep = aligner.align(pose, np.zeros_like(rgb), K)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned_occluded_keep[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)

    far_pose = flipped.copy()
    far_pose[:3, 3] = [10.0, 0.0, 0.6]
    aligned_far = aligner.align(far_pose, rgb, K)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned_far[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)

    flat = np.full_like(rgb, 128)
    aligned_flat = aligner.align(flipped, flat, K)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned_flat[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)

    saturated = np.full_like(rgb, 255)
    aligned_sat = aligner.align(flipped, saturated, K)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned_sat[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)

    # The next visible frame re-acquires the color lock.
    recovered = aligner.align(flipped, rgb, K)
    assert aligner.has_lock
    np.testing.assert_allclose(recovered[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)

    # None pose clears has_lock but keeps the last axis until reset().
    assert aligner.align(None, rgb, K) is None
    assert not aligner.has_lock
    np.testing.assert_allclose(aligner.align(flipped, flat, K)[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)

    aligner.reset()
    assert not aligner.has_lock
    assert aligner._last_axis is None
    assert aligner.align(None, rgb, K) is None
    np.testing.assert_allclose(aligner.align(flipped, flat, K)[:3, 2], [-1.0, 0.0, 0.0], atol=1e-6)


def test_color_aligner_mask_depth_and_blue_polarity_gating():
    from unitree_dex5s_pen_spin.fp5d.selection import CylinderColorAligner

    rgb, K, pose = _bicolor_scene(blue_on_plus=True)

    # Mask gating: an empty mask or a mask that misses either end clears the lock.
    aligner = CylinderColorAligner()
    empty_mask = np.zeros(rgb.shape[:2], dtype=bool)
    assert aligner.contrast(rgb, pose, K, mask=empty_mask) is None
    aligned = aligner.align(pose, rgb, K, mask=empty_mask)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
    plus_only = np.zeros(rgb.shape[:2], dtype=bool)
    plus_only[220:260, 400:450] = True
    assert aligner.contrast(rgb, pose, K, mask=plus_only) is None
    aligner.align(pose, rgb, K, mask=plus_only)
    assert not aligner.has_lock
    full_mask = np.ones(rgb.shape[:2], dtype=bool)
    assert aligner.contrast(rgb, pose, K, mask=full_mask) is not None
    aligner.align(pose, rgb, K, mask=full_mask)
    assert aligner.has_lock

    # Depth gating: a finger closer than 25 mm occludes the blue end.
    depth = np.full(rgb.shape[:2], 600, dtype=np.uint16)
    occluded = depth.copy()
    occluded[220:260, 400:450] = 560
    aligner = CylinderColorAligner()
    assert aligner.contrast(rgb, pose, K, depth_mm=occluded) is None
    aligned = aligner.align(pose, rgb, K, depth_mm=occluded)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
    within_tol = depth.copy()
    within_tol[220:260, 400:450] = 580
    assert aligner.contrast(rgb, pose, K, depth_mm=within_tol) is not None
    aligner.align(pose, rgb, K, depth_mm=within_tol)
    assert aligner.has_lock

    # Blue-polarity floor: warm wood vs grey hand passes the margin but is not blue.
    warm_wood = (140, 120, 110)  # B - R = -30
    grey_hand = (120, 120, 115)  # B - R = -5
    polarity_rgb = np.zeros_like(rgb)
    polarity_rgb[220:260, 400:450] = warm_wood
    polarity_rgb[220:260, 190:240] = grey_hand
    aligner = CylinderColorAligner()
    contrast = aligner.contrast(polarity_rgb, pose, K)
    assert contrast == pytest.approx(-25.0)
    assert abs(contrast) >= aligner.margin
    aligned = aligner.align(pose, polarity_rgb, K)
    assert not aligner.has_lock
    np.testing.assert_allclose(aligned[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)


def test_color_align_cli_flag_controls_pose_orientation(monkeypatch):
    import sys
    import time
    import types
    from contextlib import contextmanager, nullcontext

    import cv2 as cv

    from unitree_dex5s_pen_spin.fp5d import observer

    rgb, K, pose = _bicolor_scene(blue_on_plus=False)  # blue on -X; +Z starts on warm end
    depth = np.full((480, 640), 600, np.uint16)
    mask = np.zeros((480, 640), bool)
    mask[210:270, 180:460] = True

    class RecordingObserver:
        last = None

        def __init__(self, T, clip):
            self.camera_pose = None
            self.pushed = []
            self.directed = []
            RecordingObserver.last = self

        def push(self, number, stamp, p, mode=None, *, directed=False):
            self.directed.append(directed)
            self.pushed.append(None if p is None else p.copy())
            self.camera_pose = p
            return {
                "timestamp": stamp,
                "clip": "clip_002",
                "frame": "palm_link",
                "quaternion_order": "wxyz",
                "valid": p is not None,
                "mode": mode or "FP",
            }

    class ColorFrame:
        def __init__(self):
            self.stamp = time.time() * 1000

        def get_data(self):
            return rgb

        def get_frame_number(self):
            return 1

        def get_frame_timestamp_domain(self):
            return "system"

        def get_timestamp(self):
            return self.stamp

    class DepthFrame:
        def get_data(self):
            return depth

    class Frameset:
        def get_color_frame(self):
            return ColorFrame()

        def get_depth_frame(self):
            return DepthFrame()

    class Pipe:
        def wait_for_frames(self):
            return Frameset()

    @contextmanager
    def stream(serial, expected_K):
        yield Pipe(), "cam-1", K

    estimator = Mock()
    estimator.register.return_value = Mock(pose=pose)
    estimator.track.return_value = Mock(pose=pose)

    class EstimatorContext:
        def __enter__(self):
            return estimator

        def __exit__(self, *a):
            return False

    rs = types.ModuleType("pyrealsense2")
    rs.stream = types.SimpleNamespace(color="color")
    rs.timestamp_domain = types.SimpleNamespace(global_time="global", system_time="system")
    rs.align = lambda s: types.SimpleNamespace(process=lambda f: f)
    fp = types.ModuleType("foundation_pose_nvidia")
    fp.Estimator = lambda opts, runtime: EstimatorContext()
    fp.EstimatorOptions = lambda *a, **k: Mock()
    fp.RuntimeConfig = lambda *a, **k: Mock()
    fp.Precision = types.SimpleNamespace(FP16=Mock())
    torch_mod = types.ModuleType("torch")
    torch_mod.inference_mode = nullcontext
    torch_mod.autocast = lambda *a, **k: nullcontext()
    torch_mod.bfloat16 = Mock()
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: True)

    for name, mod in (
        ("pyrealsense2", rs),
        ("foundation_pose_nvidia", fp),
        ("torch", torch_mod),
        ("zmq", types.ModuleType("zmq")),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    class Tracker:
        def __init__(self, predictor):
            self.target = None

        def update(self, rgb_frame, depth_mm, K_frame):
            return mask, "SAM"

        def reset(self, status="reset"):
            pass

    from unitree_dex5s_pen_spin.fp5d import preview as preview_module

    monkeypatch.setattr(observer, "rgbd_stream", stream)
    monkeypatch.setattr(observer, "build_predictor", lambda *a: Mock())
    monkeypatch.setattr(observer, "SelectedCylinder", Tracker)
    monkeypatch.setattr(observer, "Observer", RecordingObserver)
    monkeypatch.setattr(preview_module, "preview", lambda *a, **k: rgb)
    monkeypatch.setattr(cv, "namedWindow", Mock())
    monkeypatch.setattr(cv, "setMouseCallback", Mock())
    monkeypatch.setattr(cv, "imshow", Mock())
    monkeypatch.setattr(cv, "destroyAllWindows", Mock())
    monkeypatch.setattr(cv, "waitKey", lambda _: ord("q"))
    monkeypatch.setattr(cv, "getWindowProperty", lambda *_: 1)

    base = [
        "observe",
        "--calibration",
        ".",
        "--clip",
        "clip_002",
        "--fp-root",
        ".",
        "--sam-root",
        ".",
        "--pen",
        "cylinder",
        "--cylinder-type",
        "black-ring",
        "--seed",
        "click",
        "--preview-only",
    ]
    monkeypatch.setattr(sys, "argv", base)
    observer.main()
    pushed_off = RecordingObserver.last.pushed[-1]
    np.testing.assert_allclose(pushed_off[:3, 2], [1.0, 0.0, 0.0], atol=1e-6)
    assert RecordingObserver.last.directed[-1] is False

    monkeypatch.setattr(sys, "argv", base + ["--color-align"])
    observer.main()
    pushed_on = RecordingObserver.last.pushed[-1]
    np.testing.assert_allclose(pushed_on[:3, 2], [-1.0, 0.0, 0.0], atol=1e-6)
    assert RecordingObserver.last.directed[-1] is True
    np.testing.assert_allclose(pushed_on[:3, 3], [0.0, 0.0, 0.6])
    assert np.linalg.det(pushed_on[:3, :3]) == pytest.approx(1.0)


def test_observer_directed_preserves_blue_end_and_handles_antiparallel():
    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    def pose_with_axis(axis):
        z = np.asarray(axis, dtype=float)
        z /= np.linalg.norm(z)
        helper = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = np.cross(helper, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((x, y, z))
        pose[:3, 3] = [0.0, 0.0, 0.57]
        return pose

    T = np.eye(4)

    # Undirected default still flips the shaft to retain +X continuity
    undirected = Observer(T, "clip_002")
    undirected.rotation = Rotation.identity()
    tilted = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    msg = undirected.push(0, 10.0, pose_with_axis(tilted), "Track")
    assert msg["valid"]
    np.testing.assert_allclose(
        undirected.rotation.as_matrix()[:, 0], -tilted, atol=1e-6
    )

    # Directed mode keeps the blue-aligned shaft axis without negating it
    directed = Observer(T, "clip_002")
    directed.rotation = Rotation.identity()
    msg = directed.push(0, 10.0, pose_with_axis(tilted), "Track", directed=True)
    assert msg["valid"]
    np.testing.assert_allclose(directed.rotation.as_matrix()[:, 0], tilted, atol=1e-6)

    # Exact antiparallel initial shaft (-X) rotates cleanly by 180 degrees
    antiparallel = Observer(T, "clip_002")
    antiparallel.rotation = Rotation.identity()
    msg = antiparallel.push(0, 10.0, pose_with_axis([-1.0, 0.0, 0.0]), "Track", directed=True)
    assert msg["valid"]
    np.testing.assert_allclose(
        antiparallel.rotation.as_matrix()[:, 0], [-1.0, 0.0, 0.0], atol=1e-6
    )
    assert np.all(np.isfinite(msg["pen"]["quaternion"]))
    assert np.linalg.det(antiparallel.rotation.as_matrix()) == pytest.approx(1.0)

    # Reversing from -X back to +X at a short interval is held on the first
    # suspicious frame and accepted on the second consecutive confirming frame.
    msg = antiparallel.push(1, 10.0 + 1 / 30, pose_with_axis([1.0, 0.0, 0.0]), "Track", directed=True)
    assert msg["valid"]
    assert msg["directed"] is False
    np.testing.assert_allclose(
        antiparallel.rotation.as_matrix()[:, 0], [-1.0, 0.0, 0.0], atol=1e-6
    )
    msg = antiparallel.push(2, 10.0 + 2 / 30, pose_with_axis([1.0, 0.0, 0.0]), "Track", directed=True)
    assert msg["valid"]
    assert msg["directed"] is True
    np.testing.assert_allclose(
        antiparallel.rotation.as_matrix()[:, 0], [1.0, 0.0, 0.0], atol=1e-6
    )
    assert np.all(np.isfinite(msg["pen"]["quaternion"]))

    # A 180-degree reversal after a gap >= 120 ms is accepted immediately.
    gap = Observer(T, "clip_002")
    gap.rotation = Rotation.identity()
    msg = gap.push(0, 10.0, pose_with_axis([-1.0, 0.0, 0.0]), "Track", directed=True)
    assert msg["valid"] and msg["directed"] is True
    msg = gap.push(1, 10.15, pose_with_axis([1.0, 0.0, 0.0]), "Track", directed=True)
    assert msg["valid"] and msg["directed"] is True
    np.testing.assert_allclose(
        gap.rotation.as_matrix()[:, 0], [1.0, 0.0, 0.0], atol=1e-6
    )

    # Observer.cylinder forwards the directed keyword
    cylinder = Observer(T, "clip_002")
    cylinder.rotation = Rotation.identity()
    msg = cylinder.cylinder(2, 10.0, pose_with_axis([-1.0, 0.0, 0.0]), "Track", directed=True)
    assert msg["valid"]
    np.testing.assert_allclose(
        cylinder.rotation.as_matrix()[:, 0], [-1.0, 0.0, 0.0], atol=1e-6
    )


def _observer_pose(axis):
    z = np.asarray(axis, dtype=float)
    z = z / np.linalg.norm(z)
    helper = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, y, z))
    pose[:3, 3] = [0.0, 0.0, 0.57]
    return pose


def test_observer_message_emits_directed_flag():
    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    observer = Observer(np.eye(4), "clip_002")
    observer.rotation = Rotation.identity()
    pose = _observer_pose([1.0, 0.0, 0.0])
    msg = observer.message(10.0, None, "NoMask")
    assert msg["valid"] is False and msg["directed"] is False
    msg = observer.message(10.0, None, "Rejected", directed=True)
    assert msg["valid"] is False and msg["directed"] is True
    msg = observer.message(10.1, pose, "Track")
    assert msg["valid"] is True and msg["directed"] is False
    msg = observer.message(10.2, pose, "Track", directed=True)
    assert msg["valid"] is True and msg["directed"] is True


def test_observer_velocity_extrapolation_bridges_dropped_frame():
    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    observer = Observer(np.eye(4), "clip_002")
    observer.rotation = Rotation.identity()
    omega = 10.9  # rad/s: ~50 deg per 80 ms frame, ~100 deg across a dropped frame
    for i, stamp in enumerate((0.0, 0.08, 0.16)):
        theta = omega * stamp
        msg = observer.push(i, stamp, _observer_pose([np.cos(theta), np.sin(theta), 0.0]), "Track")
        assert msg["valid"]
        np.testing.assert_allclose(
            observer.rotation.as_matrix()[:, 0],
            [np.cos(theta), np.sin(theta), 0.0],
            atol=1e-6,
        )

    dropped = observer.push(3, 0.24, None, "NoMask")
    assert not dropped["valid"] and dropped["directed"] is False

    theta = omega * 0.32
    msg = observer.push(4, 0.32, _observer_pose([np.cos(theta), np.sin(theta), 0.0]), "Track")
    assert msg["valid"]
    rotation = observer.rotation.as_matrix()
    np.testing.assert_allclose(
        rotation[:, 0], [np.cos(theta), np.sin(theta), 0.0], atol=1e-6
    )
    assert np.all(np.isfinite(msg["pen"]["quaternion"]))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_observer_velocity_stationary_jitter_and_gap_reset():
    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    rng = np.random.default_rng(11)
    observer = Observer(np.eye(4), "clip_002")
    observer.rotation = Rotation.identity()
    for i in range(30):
        jitter = rng.normal(0.0, 0.003)
        msg = observer.push(
            i, i * 0.04, _observer_pose([np.cos(jitter), np.sin(jitter), 0.0]), "Track"
        )
        assert msg["valid"]
        assert float(observer.rotation.as_matrix()[:, 0] @ np.array([1.0, 0.0, 0.0])) > 0.999

    spin = Observer(np.eye(4), "clip_002")
    spin.rotation = Rotation.identity()
    omega = 10.0
    for i, stamp in enumerate((0.0, 0.08, 0.16)):
        theta = omega * stamp
        spin.push(i, stamp, _observer_pose([np.cos(theta), np.sin(theta), 0.0]), "Track")
    assert np.linalg.norm(spin._omega) > 1.0
    spin.push(3, 0.16 + 0.35, _observer_pose([1.0, 0.0, 0.0]), "Track")
    np.testing.assert_allclose(spin._omega, 0.0)


def test_observer_short_interval_directed_confirmation_gate():
    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    def axis_about_z(angle):
        return [np.cos(angle), np.sin(angle), 0.0]

    # Single 155-degree directed flip at 60 ms is held continuous, then recovers.
    held = Observer(np.eye(4), "clip_002")
    held.rotation = Rotation.identity()
    msg = held.push(0, 10.0, _observer_pose(axis_about_z(0.0)), "Track", directed=True)
    assert msg["directed"] is True
    msg = held.push(
        1, 10.06, _observer_pose(axis_about_z(np.radians(155.0))), "Track", directed=True
    )
    assert msg["valid"] and msg["directed"] is False
    held_axis = held.rotation.as_matrix()[:, 0]
    assert float(held_axis @ np.array(axis_about_z(0.0))) > 0.5
    msg = held.push(2, 10.12, _observer_pose(axis_about_z(0.0)), "Track", directed=True)
    assert msg["valid"] and msg["directed"] is True
    np.testing.assert_allclose(held.rotation.as_matrix()[:, 0], axis_about_z(0.0), atol=1e-6)

    # A second consecutive confirming frame commits the 155-degree reversal.
    committed = Observer(np.eye(4), "clip_002")
    committed.rotation = Rotation.identity()
    committed.push(0, 10.0, _observer_pose(axis_about_z(0.0)), "Track", directed=True)
    msg = committed.push(
        1, 10.06, _observer_pose(axis_about_z(np.radians(155.0))), "Track", directed=True
    )
    assert msg["valid"] and msg["directed"] is False
    msg = committed.push(
        2, 10.12, _observer_pose(axis_about_z(np.radians(155.0))), "Track", directed=True
    )
    assert msg["valid"] and msg["directed"] is True
    np.testing.assert_allclose(
        committed.rotation.as_matrix()[:, 0],
        axis_about_z(np.radians(155.0)),
        atol=1e-6,
    )

    # A 127-degree catch-up at 140 ms (>= 120 ms) is accepted immediately.
    catchup = Observer(np.eye(4), "clip_002")
    catchup.rotation = Rotation.identity()
    catchup.push(0, 10.0, _observer_pose(axis_about_z(0.0)), "Track", directed=True)
    msg = catchup.push(
        1, 10.14, _observer_pose(axis_about_z(np.radians(127.0))), "Track", directed=True
    )
    assert msg["valid"] and msg["directed"] is True
    np.testing.assert_allclose(
        catchup.rotation.as_matrix()[:, 0],
        axis_about_z(np.radians(127.0)),
        atol=1e-6,
    )


def test_observer_velocity_resets_on_ninety_degree_jump():
    from unitree_dex5s_pen_spin.fp5d.observer import Observer

    observer = Observer(np.eye(4), "clip_002")
    observer.rotation = Rotation.identity()
    omega = 10.0
    for i, stamp in enumerate((0.0, 0.04, 0.08)):
        theta = omega * stamp
        observer.push(
            i,
            stamp,
            _observer_pose([np.cos(theta), np.sin(theta), 0.0]),
            "Track",
            directed=True,
        )
    assert np.linalg.norm(observer._omega) > 1.0
    jump = omega * 0.08 + np.radians(95.0)
    observer.push(
        3,
        0.12,
        _observer_pose([np.cos(jump), np.sin(jump), 0.0]),
        "Track",
        directed=True,
    )
    np.testing.assert_allclose(observer._omega, 0.0)
