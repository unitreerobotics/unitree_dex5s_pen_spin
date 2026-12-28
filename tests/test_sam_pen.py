# SPDX-License-Identifier: BSD-3-Clause
from unittest.mock import Mock

import numpy as np
import pytest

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
    np.testing.assert_allclose(track_depth, 0.6)
    np.testing.assert_array_equal(track_K, K)
    assert not estimator.register.called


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

    monkeypatch.setattr(preview_module, "preview", lambda *a: rgb)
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
            "--preview-only",
        ],
    )

    observer.main()

    assert estimator.register.call_count == 2
    assert estimator.track.call_count == 1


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
    assert observer.build_parser().parse_args(base[1:]).sam_interval == 2
    monkeypatch.setattr("sys.argv", base + ["--sam-interval", "0"])
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    assert "--sam-interval" in capsys.readouterr().err.split("error:")[-1]
