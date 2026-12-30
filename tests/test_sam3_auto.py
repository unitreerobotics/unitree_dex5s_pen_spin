# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for SAM 3 auto-seeding, stepped cylinder geometry checks, and observer hooks."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import types
from contextlib import contextmanager, nullcontext
from pathlib import Path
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
    from unitree_dex5s_pen_spin.fp5d import observer
    from unitree_dex5s_pen_spin.fp5d.sam3_detector import (
        DEFAULT_REJECT_REACQUIRE,
        HIGH_CONFIDENCE_EARLY_EXIT,
        PALM_WORKSPACE_CENTER_M,
        AutoCylinder,
        Detection,
        Sam3Detector,
        clean_seed_mask,
        select_pen_candidate,
    )
    from unitree_dex5s_pen_spin.fp5d.selection import (
        CYLINDER_GEOMETRY,
        cylinder_geometry,
    )


class _Scores(np.ndarray):
    def detach(self):
        return self

    def float(self):
        return self.astype(np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _pen_mask(h=480, w=640, x0=195, x1=445, y0=230, y1=250):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _K():
    return np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)


def test_clean_seed_mask_merges_collinear_and_rejects_outliers():
    depth = np.full((480, 640), 600, dtype=np.uint16)
    mask = np.zeros((480, 640), dtype=bool)
    # Two collinear segments separated by a finger occlusion gap of 40 px
    mask[230:250, 180:290] = True
    mask[230:250, 330:440] = True
    # Off-axis outlier component
    mask[100:125, 290:320] = True
    # Different-depth collinear outlier component
    mask[230:250, 460:510] = True
    depth[230:250, 460:510] = 900
    # Distant collinear outlier (gap > 160 px)
    mask[230:250, 0:20] = True

    cleaned = clean_seed_mask(mask, depth)
    assert cleaned[240, 230] and cleaned[240, 385]
    assert not cleaned[112, 305]
    assert not cleaned[240, 485]
    assert not cleaned[240, 10]
    # 1 px halo erosion applied when enough valid depth remains
    assert not cleaned[230, 230]


def test_select_pen_candidate_depth_palm_and_foreground():
    K = _K()
    depth = np.full((480, 640), 600, dtype=np.uint16)
    m_main = _pen_mask(x0=195, x1=445)
    m_tiny_depth = _pen_mask(x0=195, x1=445, y0=120, y1=140)
    depth_low = depth.copy()
    depth_low[120:140, 195:445] = 0
    depth_low[120:130, 195:205] = 600  # only 100 px valid depth (< 150)

    det_low = Detection(mask=m_tiny_depth, score=0.95, prompt="pen")
    det_far = Detection(mask=m_main, score=0.80, prompt="pen")
    assert select_pen_candidate([det_low], depth_low, K) is None
    chosen = select_pen_candidate([det_low, det_far], depth_low, K)
    assert chosen is not None and chosen.score == pytest.approx(0.80)

    # Palm workspace filter excludes distant target when T_palm_color is provided
    T_near = np.eye(4)
    T_near[2, 3] = -0.55  # maps z=0.60 -> palm z=0.05 (inside 0.25m radius)
    assert select_pen_candidate([det_far], depth, K, T_palm_color=T_near) is not None
    T_away = np.eye(4)
    T_away[2, 3] = 0.0  # maps z=0.60 -> palm z=0.60 (outside 0.25m radius)
    assert select_pen_candidate([det_far], depth, K, T_palm_color=T_away) is None


def test_sam3_detector_detect_best_early_exit_and_fallback(monkeypatch):
    pytest.importorskip("PIL.Image")
    K = _K()
    depth = np.full((480, 640), 600, dtype=np.uint16)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    mask = _pen_mask()

    det = Sam3Detector.__new__(Sam3Detector)
    det.prompts = ("pen", "marker", "stick")
    det.device = "cpu"
    det.processor = Mock()
    det.processor.set_image.return_value = {}

    torch_mod = types.ModuleType("torch")
    torch_mod.inference_mode = nullcontext
    torch_mod.autocast = lambda *a, **k: nullcontext()
    torch_mod.bfloat16 = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    # Without a palm transform all prompts are evaluated even at high confidence
    calls = []

    def fake_prompt(state, prompt):
        calls.append(prompt)
        return [Detection(mask=mask, score=HIGH_CONFIDENCE_EARLY_EXIT, prompt=prompt)]

    det.detect_for_prompt = fake_prompt
    best = det.detect_best(rgb, depth, K)
    assert best is not None and best.prompt == "pen"
    assert calls == ["pen", "marker", "stick"]

    # Early exit only when high confidence AND candidate is near workspace center
    calls.clear()
    T_center = np.eye(4)
    T_center[:3, 3] = PALM_WORKSPACE_CENTER_M - np.array([0.0, 0.0, 0.6])
    best = det.detect_best(rgb, depth, K, T_palm_color=T_center)
    assert best is not None and best.prompt == "pen"
    assert calls == ["pen"]

    # Cross-prompt accumulation when below early exit threshold
    calls.clear()
    scores = {"pen": 0.40, "marker": 0.58, "stick": 0.45}

    def fake_prompt_low(state, prompt):
        calls.append(prompt)
        return [Detection(mask=mask, score=scores[prompt], prompt=prompt)]

    det.detect_for_prompt = fake_prompt_low
    best = det.detect_best(rgb, depth, K)
    assert best is not None and best.prompt == "marker" and best.score == pytest.approx(0.58)
    assert calls == ["pen", "marker", "stick"]


def test_auto_cylinder_throttles_preserves_timer_and_reacquires(monkeypatch):
    K = _K()
    depth = np.full((480, 640), 600, dtype=np.uint16)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    good_mask = _pen_mask()
    bad_mask = np.zeros_like(good_mask)
    bad_mask[10:15, 10:15] = True

    sam = Mock()
    sam.condition_state = {
        "output_dict": {"non_cond_frame_outputs": {}, "cond_frame_outputs": {0: "seed"}}
    }
    detector = Mock()
    detector.detect_best.side_effect = [
        Detection(mask=bad_mask, score=0.5, prompt="pen"),
        Detection(mask=good_mask, score=0.8, prompt="marker"),
        Detection(mask=good_mask, score=0.9, prompt="pen"),
    ]

    now = [10.0]
    monkeypatch.setattr("unitree_dex5s_pen_spin.fp5d.sam3_detector.time.monotonic", lambda: now[0])
    tracker = AutoCylinder(sam, detector, detect_interval_s=0.25, reacquire_misses=3)

    # First call runs detection, geometry fails, timer MUST be preserved (no retry storm)
    assert tracker.update(rgb, depth, K)[0] is None
    assert detector.detect_best.call_count == 1
    assert tracker.last_detect_t == pytest.approx(10.0)

    # Within detect_interval_s -> throttled
    now[0] = 10.10
    assert tracker.update(rgb, depth, K)[0] is None
    assert detector.detect_best.call_count == 1

    # After interval -> seeds cleanly
    now[0] = 10.30
    m, status = tracker.update(rgb, depth, K)
    assert m is not None and status == "SAM3(marker 0.80)"
    assert tracker.target is not None

    # 3 consecutive misses trigger re-acquisition
    empty_logits = np.zeros((1, 1, 480, 640), dtype=float).view(_Scores)
    sam.track.return_value = ([1], empty_logits)
    assert tracker.update(rgb, depth, K)[0] is None
    assert tracker.update(rgb, depth, K)[0] is None
    now[0] = 11.00
    m, status = tracker.update(rgb, depth, K)
    assert m is not None and status == "SAM3(pen 0.90)"
    assert detector.detect_best.call_count == 3


def test_detect_for_prompt_handles_bool_float_logits_scalar_and_empty():
    det = Sam3Detector.__new__(Sam3Detector)

    class _FakeProcessor:
        def __init__(self, out):
            self.out = out

        def set_text_prompt(self, prompt, state):
            return self.out

    # Empty (0, 1, H, W) and None outputs
    for empty_out in (
        {"masks": None, "scores": None},
        {"masks": np.zeros((0, 1, 4, 4), dtype=bool), "scores": np.zeros((0,))},
    ):
        det.processor = _FakeProcessor(empty_out)
        assert det.detect_for_prompt({}, "pen") == []

    # Bool (N, 1, H, W) with boxes sorted descending by score
    bool_masks = np.zeros((2, 1, 4, 4), dtype=bool)
    bool_masks[0, 0, 0, 0] = True
    bool_masks[1, 0, 1:3, 1:3] = True
    det.processor = _FakeProcessor(
        {
            "masks": bool_masks,
            "scores": np.array([0.4, 0.9], dtype=np.float32).view(_Scores),
            "boxes": np.array([[0, 0, 1, 1], [1, 1, 3, 3]], dtype=np.float32),
        }
    )
    res = det.detect_for_prompt({}, "pen")
    assert [r.score for r in res] == pytest.approx([0.9, 0.4])
    assert res[0].box == (1.0, 1.0, 3.0, 3.0)
    assert res[0].mask.sum() == 4 and res[0].mask.dtype == bool

    # Float probabilities in [0, 1] threshold at 0.5
    probs = np.array([[[[0.2, 0.8], [0.5, 0.9]]]], dtype=np.float32)
    det.processor = _FakeProcessor({"masks": probs, "scores": np.array([0.7])})
    res = det.detect_for_prompt({}, "pen")
    assert len(res) == 1 and res[0].mask.sum() == 2

    # Signed float logits: negative values MUST be False, NaN MUST be False
    logits = np.array([[[[-5.0, 2.0], [np.nan, -0.1]]]], dtype=np.float32)
    det.processor = _FakeProcessor({"masks": logits, "scores": np.array(0.8)})  # 0D scalar score
    res = det.detect_for_prompt({}, "marker")
    assert len(res) == 1 and res[0].score == pytest.approx(0.8)
    assert res[0].mask.sum() == 1 and bool(res[0].mask[0, 1])

    # All-NaN float mask produces empty mask without crashing
    all_nan = np.full((1, 1, 2, 2), np.nan, dtype=np.float32)
    det.processor = _FakeProcessor({"masks": all_nan, "scores": np.array([0.6])})
    res = det.detect_for_prompt({}, "stick")
    assert len(res) == 1 and res[0].mask.sum() == 0


def test_sam3_detector_init_validation(tmp_path):
    with pytest.raises(FileNotFoundError, match="SAM3_CKPT"):
        Sam3Detector(tmp_path / "missing.pt")

    fake_ckpt = tmp_path / "sam3.pt"
    fake_ckpt.write_bytes(b"")
    with pytest.raises(ValueError, match="non-empty"):
        Sam3Detector(fake_ckpt, prompts=("  ", ""))
    for bad_thr in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError, match="threshold"):
            Sam3Detector(fake_ckpt, threshold=bad_thr)


def test_select_pen_candidate_ranks_foreground_and_palm_workspace():
    K = _K()
    # Two valid pen masks in foreground mode: closer/centered beats farther/off-center
    depth = np.full((480, 640), 750, dtype=np.uint16)
    m_center_near = _pen_mask(x0=195, x1=445, y0=230, y1=250)
    depth[230:250, 195:445] = 450  # p_cam ~ [0, 0, 0.45], centered
    m_edge_far = _pen_mask(x0=30, x1=280, y0=40, y1=60)
    # Both have identical score; centered + closer must win in foreground mode
    d_near = Detection(mask=m_center_near, score=0.70, prompt="pen")
    d_far = Detection(mask=m_edge_far, score=0.70, prompt="marker")
    chosen = select_pen_candidate([d_far, d_near], depth, K)
    assert chosen is not None and chosen.prompt == "pen"

    # Non-identity rotated T_palm_color: map camera p_cam to palm workspace
    rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = [0.0, 0.09, -0.39]  # m_center_near (0, 0, 0.45) -> palm [0.0, 0.09, 0.06]
    # Place second valid mask shifted slightly away from palm workspace center but still inside 0.25 m
    m_offset = _pen_mask(x0=195, x1=445, y0=300, y1=320)
    depth[300:320, 195:445] = 450
    d_ws = Detection(mask=m_center_near, score=0.70, prompt="pen")
    d_off = Detection(mask=m_offset, score=0.70, prompt="stick")
    chosen_palm = select_pen_candidate([d_off, d_ws], depth, K, T_palm_color=T)
    assert chosen_palm is not None and chosen_palm.prompt == "pen"
    assert select_pen_candidate([], depth, K) is None


def test_auto_cylinder_post_inference_cooldown_and_immediate_reacquire(monkeypatch):
    K = _K()
    depth = np.full((480, 640), 600, dtype=np.uint16)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    good_mask = _pen_mask()

    sam = Mock()
    sam.condition_state = {
        "output_dict": {"non_cond_frame_outputs": {}, "cond_frame_outputs": {0: "seed"}}
    }
    now = [10.0]

    def slow_detect(*a, **k):
        # Simulate slow SAM 3 call taking 0.40s (> 0.25s interval)
        now[0] += 0.40

    detector = Mock()
    detector.detect_best.side_effect = slow_detect
    monkeypatch.setattr("unitree_dex5s_pen_spin.fp5d.sam3_detector.time.monotonic", lambda: now[0])

    with pytest.raises(ValueError):
        AutoCylinder(sam, detector, palm_radius_m=0.0)
    with pytest.raises(ValueError):
        AutoCylinder(sam, detector, detect_interval_s=-0.1)
    with pytest.raises(ValueError):
        AutoCylinder(sam, detector, reacquire_misses=0)

    tracker = AutoCylinder(sam, detector, detect_interval_s=0.25, reacquire_misses=2)
    assert tracker.update(rgb, depth, K)[0] is None
    assert detector.detect_best.call_count == 1
    assert tracker.last_detect_t == pytest.approx(10.40)

    # 0.15s after completion -> still inside post-inference cooldown (must be throttled)
    now[0] = 10.55
    assert tracker.update(rgb, depth, K)[0] is None
    assert detector.detect_best.call_count == 1

    # After cooldown -> seeds cleanly
    now[0] = 10.70
    detector.detect_best.side_effect = [
        Detection(mask=good_mask, score=0.75, prompt="marker"),
        Detection(mask=good_mask, score=0.92, prompt="pen"),
    ]
    m, status = tracker.update(rgb, depth, K)
    assert m is not None and status == "SAM3(marker 0.75)"
    assert tracker.last_prompt == "marker" and tracker.last_score == pytest.approx(0.75)

    # Trigger reacquire_misses immediately (even within detect_interval_s of last_detect_t)
    empty_logits = np.zeros((1, 1, 480, 640), dtype=float).view(_Scores)
    sam.track.return_value = ([1], empty_logits)
    assert tracker.update(rgb, depth, K)[0] is None
    now[0] = 10.72  # only 0.02s later!
    m, status = tracker.update(rgb, depth, K)
    assert m is not None and status == "SAM3(pen 0.92)"
    assert tracker.last_prompt == "pen" and tracker.last_score == pytest.approx(0.92)


def test_observer_cli_validation_and_flickering_reject_reacquire(monkeypatch, capsys):
    import cv2 as cv

    # Missing --cylinder-type lists the built-in profiles
    base = [
        "observe", "--calibration", ".", "--fp-root", ".", "--sam-root", ".",
        "--clip", "clip_002", "--pen", "cylinder",
    ]
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "black-ring" in err and "pink-ends" in err

    # Invalid --sam3-threshold (checked before heavy imports)
    for extra in (
        ["--cylinder-type", "black-ring", "--sam3-threshold", "0.0"],
        ["--cylinder-type", "black-ring", "--sam3-threshold", "1.0"],
    ):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit) as exc:
            observer.main()
        assert exc.value.code == 2

    # Alternating Rejected + NoMask while target is active still triggers re-acquire
    K = _K()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 600, dtype=np.uint16)
    mask = _pen_mask()
    bad_pose = np.eye(4)
    bad_pose[2, 3] = 2.5

    # Produce DEFAULT_REJECT_REACQUIRE rejects interspersed with NoMask frames
    seq = []
    for _ in range(DEFAULT_REJECT_REACQUIRE):
        seq.append((mask, "SAM"))
        seq.append((None, "Searching"))

    class FakeAuto:
        instance = None

        def __init__(self, predictor, detector, T_palm_color=None, **kwargs):
            self.target = object()
            self.resets = []
            self.kwargs = kwargs
            self._i = 0
            FakeAuto.instance = self

        def update(self, rgb, depth, K):
            item = seq[self._i] if self._i < len(seq) else (None, "Searching")
            self._i += 1
            return item

        def reset(self, status="reset"):
            self.resets.append(status)

    class ColorFrame:
        def __init__(self, n):
            self.n = n
            self.t = time.time() * 1000

        def get_data(self):
            return rgb

        def get_frame_number(self):
            return self.n

        def get_frame_timestamp_domain(self):
            return "system"

        def get_timestamp(self):
            return self.t

    class DepthFrame:
        def get_data(self):
            return depth

    class Frameset:
        def __init__(self, n):
            self.c = ColorFrame(n)
            self.d = DepthFrame()

        def get_color_frame(self):
            return self.c

        def get_depth_frame(self):
            return self.d

    class Pipe:
        def __init__(self):
            self.n = 0

        def wait_for_frames(self):
            self.n += 1
            return Frameset(self.n)

    @contextmanager
    def stream(serial, expected_K):
        yield Pipe(), "cam-1", K

    estimator = Mock()
    estimator.register.return_value = Mock(pose=bad_pose)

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

    # Empty --sam3-prompts (validated after module imports)
    monkeypatch.setattr(
        sys,
        "argv",
        base + ["--cylinder-type", "black-ring", "--seed", "sam3", "--sam3-prompts", " , ", "--preview-only"],
    )
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2

    # --seed sam3 requires CUDA before constructing the detector
    monkeypatch.setattr(torch_mod, "cuda", types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(
        sys,
        "argv",
        base + ["--cylinder-type", "black-ring", "--seed", "sam3", "--preview-only"],
    )
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    assert "CUDA" in capsys.readouterr().err
    monkeypatch.setattr(torch_mod, "cuda", types.SimpleNamespace(is_available=lambda: True))

    monkeypatch.setattr(observer, "rgbd_stream", stream)
    monkeypatch.setattr(observer, "build_predictor", lambda *a: Mock())
    monkeypatch.setattr(observer, "Sam3Detector", lambda *a, **k: Mock())
    monkeypatch.setattr(observer, "AutoCylinder", FakeAuto)
    from unitree_dex5s_pen_spin.fp5d import preview as preview_module

    monkeypatch.setattr(preview_module, "preview", lambda *a, **k: rgb)
    monkeypatch.setattr(cv, "namedWindow", Mock())
    monkeypatch.setattr(cv, "setMouseCallback", Mock())
    monkeypatch.setattr(cv, "imshow", Mock())
    monkeypatch.setattr(cv, "destroyAllWindows", Mock())
    monkeypatch.setattr(cv, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(
        cv,
        "waitKey",
        Mock(side_effect=[-1] * (len(seq) - 1) + [ord("q")]),
    )
    monkeypatch.setattr(sys, "argv", base + ["--cylinder-type", "black-ring", "--seed", "sam3", "--preview-only"])
    observer.main()
    assert FakeAuto.instance.resets == ["SAM3: re-acquiring after FP reject"]


def test_missing_sam3_ckpt_exits_cleanly(monkeypatch, capsys, tmp_path):
    rs = types.ModuleType("pyrealsense2")
    fp = types.ModuleType("foundation_pose_nvidia")
    fp.Estimator = fp.EstimatorOptions = fp.RuntimeConfig = fp.Precision = Mock()
    torch_mod = types.ModuleType("torch")
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: True)
    for name, mod in (
        ("pyrealsense2", rs),
        ("foundation_pose_nvidia", fp),
        ("torch", torch_mod),
        ("zmq", types.ModuleType("zmq")),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    def missing(*args, **kwargs):
        raise FileNotFoundError("SAM3_CKPT not found")

    monkeypatch.setattr(observer, "Sam3Detector", missing)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe",
            "--calibration",
            ".",
            "--fp-root",
            ".",
            "--sam-root",
            ".",
            "--clip",
            "clip_002",
            "--pen",
            "cylinder",
            "--cylinder-type",
            "black-ring",
            "--seed",
            "sam3",
            "--preview-only",
            "--sam3-ckpt",
            str(tmp_path / "missing.pt"),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        observer.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "SAM3_CKPT" in err and "--seed click" in err


def test_observer_sam3_init_outside_autocast_and_reject_reset_and_drain(monkeypatch):
    import cv2 as cv

    K = _K()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 600, dtype=np.uint16)
    mask = _pen_mask()
    bad_pose = np.eye(4)
    bad_pose[2, 3] = 2.5  # rejected by cylinder_pose depth check

    in_inf = [False]
    in_auto = [False]
    init_state = {}

    class _InfMode:
        def __enter__(self):
            in_inf[0] = True

        def __exit__(self, *a):
            in_inf[0] = False

    class _Autocast:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            in_auto[0] = True

        def __exit__(self, *a):
            in_auto[0] = False

    class FakeSam3:
        def __init__(self, ckpt, prompts, threshold):
            init_state["in_inf"] = in_inf[0]
            init_state["in_auto"] = in_auto[0]
            init_state["prompts"] = prompts

    class FakeAuto:
        instance = None

        def __init__(self, predictor, detector, T_palm_color=None, **kwargs):
            self.target = object()
            self.resets = []
            self.kwargs = kwargs
            self.choose_calls = 0
            FakeAuto.instance = self

        def update(self, rgb, depth, K):
            return mask, "SAM"

        def reset(self, status="reset"):
            self.resets.append(status)

        def choose(self, title, rgb, depth, K, clicks):
            self.choose_calls += 1
            clicks.clear()
            return True

    class ColorFrame:
        def __init__(self, n):
            self.n = n
            self.t = time.time() * 1000

        def get_data(self):
            return rgb

        def get_frame_number(self):
            return self.n

        def get_frame_timestamp_domain(self):
            return "system"

        def get_timestamp(self):
            return self.t

    class DepthFrame:
        def get_data(self):
            return depth

    class Frameset:
        def __init__(self, n):
            self.c = ColorFrame(n)
            self.d = DepthFrame()

        def get_color_frame(self):
            return self.c

        def get_depth_frame(self):
            return self.d

    total_frames = DEFAULT_REJECT_REACQUIRE + 2

    class Pipe:
        def __init__(self):
            self.n = 0
            self.polls = [True, True, False]
            self.poll_count = 0

        def wait_for_frames(self):
            self.n += 1
            return Frameset(self.n)

        def poll_for_frames(self):
            self.poll_count += 1
            return self.polls.pop(0) if self.polls else False

    pipe = Pipe()

    @contextmanager
    def stream(serial, expected_K):
        yield pipe, "cam-1", K

    estimator = Mock()
    estimator.register.return_value = Mock(pose=bad_pose)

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
    torch_mod.inference_mode = _InfMode
    torch_mod.autocast = _Autocast
    torch_mod.bfloat16 = Mock()
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: True)

    for name, mod in (
        ("pyrealsense2", rs),
        ("foundation_pose_nvidia", fp),
        ("torch", torch_mod),
        ("zmq", types.ModuleType("zmq")),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    mouse_cb = {}
    monkeypatch.setattr(observer, "rgbd_stream", stream)
    monkeypatch.setattr(observer, "build_predictor", lambda *a: Mock())
    monkeypatch.setattr(observer, "Sam3Detector", FakeSam3)
    monkeypatch.setattr(observer, "AutoCylinder", FakeAuto)
    from unitree_dex5s_pen_spin.fp5d import preview as preview_module

    monkeypatch.setattr(preview_module, "preview", lambda *a, **k: rgb)
    monkeypatch.setattr(cv, "namedWindow", Mock())
    monkeypatch.setattr(cv, "setMouseCallback", lambda t, cb: mouse_cb.setdefault("cb", cb))
    monkeypatch.setattr(cv, "imshow", Mock())
    monkeypatch.setattr(cv, "destroyAllWindows", Mock())
    monkeypatch.setattr(cv, "getWindowProperty", lambda *_: 1)

    wait_calls = [0]

    def fake_wait(_):
        wait_calls[0] += 1
        if wait_calls[0] == DEFAULT_REJECT_REACQUIRE + 1:
            # Trigger a click inside RGB region to invoke choose() and stale-frame drain
            mouse_cb["cb"](cv.EVENT_LBUTTONDOWN, 200, 200, 0, None)
        if wait_calls[0] >= total_frames:
            return ord("q")
        return -1

    monkeypatch.setattr(cv, "waitKey", fake_wait)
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
            "sam3",
            "--preview-only",
        ],
    )

    observer.main()

    assert init_state == {"in_inf": False, "in_auto": False, "prompts": ("pen", "marker", "stick")}
    assert "SAM3: re-acquiring after FP reject" in FakeAuto.instance.resets
    assert FakeAuto.instance.choose_calls == 1
    assert pipe.poll_count == 3


def test_launcher_sam3_args(tmp_path):
    from unitree_dex5s_pen_spin.rl.policy import ROOT

    interp = tmp_path / "python"
    interp.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    interp.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        FP5D_PYTHON=str(interp),
        FP_ROOT=str(tmp_path / "fp"),
        SAM_ROOT=str(tmp_path / "sam"),
    )
    env.pop("FP5D_SEED", None)
    env.pop("SAM3_CKPT", None)
    env.pop("SAM3_ROOT", None)
    env.pop("FP_LIBRARY", None)

    def run_obs(extra_env=None):
        run_env = dict(env, **(extra_env or {}))
        return subprocess.check_output(
            [ROOT / "scripts/fp5d.sh", "observe"], text=True, env=run_env
        ).splitlines()

    def opt(argv, name):
        return argv[argv.index(name) + 1]

    # Default is click seeding: no SAM 3 arguments are passed
    argv = run_obs()
    assert "--seed" not in argv
    assert "--sam3-ckpt" not in argv

    # Explicit click ignores SAM3_CKPT and never forwards SAM 3 options
    argv = run_obs(
        {
            "FP5D_SEED": "click",
            "SAM3_CKPT": str(tmp_path / "custom_sam3.pt"),
        }
    )
    assert "--seed" not in argv
    assert "--sam3-ckpt" not in argv

    # FP5D_SEED=sam3 without SAM3_ROOT or ../sam3 fails fast with guidance
    res = subprocess.run(
        [ROOT / "scripts/fp5d.sh", "observe"],
        capture_output=True,
        text=True,
        env=dict(env, FP5D_SEED="sam3"),
    )
    assert res.returncode == 1
    assert "SAM3_ROOT" in res.stderr and "FP5D_SEED=click" in res.stderr

    # Invalid FP5D_SEED fails fast
    res = subprocess.run(
        [ROOT / "scripts/fp5d.sh", "observe"],
        capture_output=True,
        text=True,
        env=dict(env, FP5D_SEED="bogus"),
    )
    assert res.returncode == 1 and "Invalid FP5D_SEED" in res.stderr

    # FP5D_SEED=sam3 with SAM3_ROOT forwards --seed and --sam3-ckpt
    sam3_dir = tmp_path / "sam3_checkout"
    sam3_dir.mkdir()
    ckpt = str(tmp_path / "custom_sam3.pt")
    argv = run_obs(
        {"FP5D_SEED": "sam3", "SAM3_ROOT": str(sam3_dir), "SAM3_CKPT": ckpt}
    )
    assert opt(argv, "--seed") == "sam3"
    assert opt(argv, "--sam3-ckpt") == ckpt

    # Verify SAM3_ROOT, SAM_ROOT (standalone vs legacy point-to-pose), and FP_LIBRARY resolution
    py_echo = tmp_path / "python_pp"
    py_echo.write_text('#!/bin/sh\nprintf "%s\\n%s" "$PYTHONPATH" "$FP_LIBRARY"\n')
    py_echo.chmod(0o755)
    env_pp = dict(
        env,
        FP5D_PYTHON=str(py_echo),
        FP5D_SEED="sam3",
        SAM3_ROOT=str(sam3_dir),
    )
    pp_out, fp_lib_out = subprocess.check_output(
        [ROOT / "scripts/fp5d.sh", "observe"], text=True, env=env_pp
    ).splitlines()
    pp_parts = pp_out.split(":")
    assert pp_parts[0] == str(sam3_dir)
    assert pp_parts[1] == str(tmp_path / "sam")
    assert fp_lib_out == str(tmp_path / "fp/build-gcc13/libfoundation_pose_nvidia.so")

    # Legacy point-to-pose layout + default CMake build/ directory
    legacy_sam2 = tmp_path / "sam/third_party/sam2-realtime"
    legacy_sam2.mkdir(parents=True)
    fp_build_so = tmp_path / "fp/build/libfoundation_pose_nvidia.so"
    fp_build_so.parent.mkdir(parents=True)
    fp_build_so.write_bytes(b"")
    pp_out, fp_lib_out = subprocess.check_output(
        [ROOT / "scripts/fp5d.sh", "observe"], text=True, env=env_pp
    ).splitlines()
    assert pp_out.split(":")[1] == str(legacy_sam2)
    assert fp_lib_out == str(fp_build_so)

    # Explicit invalid SAM3_ROOT fails fast instead of silently skipping
    bad_env = dict(env_pp, SAM3_ROOT=str(tmp_path / "does_not_exist"))
    res = subprocess.run(
        [ROOT / "scripts/fp5d.sh", "observe"], capture_output=True, text=True, env=bad_env
    )
    assert res.returncode == 1 and "SAM3_ROOT directory not found" in res.stderr

    # Invalid SAM3_ROOT is ignored for default and explicit click seeding
    bad_root = str(tmp_path / "does_not_exist")
    argv = run_obs({"SAM3_ROOT": bad_root})
    assert "--seed" not in argv and "--sam3-ckpt" not in argv
    click_env = dict(env, SAM3_ROOT=bad_root)
    click_env.pop("FP5D_SEED", None)
    argv = subprocess.check_output(
        [ROOT / "scripts/fp5d.sh", "observe", "--seed", "click"],
        text=True,
        env=click_env,
    ).splitlines()
    assert opt(argv, "--seed") == "click" and "--sam3-ckpt" not in argv

    # Invalid SAM3_ROOT still fails fast for --seed sam3
    res = subprocess.run(
        [ROOT / "scripts/fp5d.sh", "observe", "--seed", "sam3"],
        capture_output=True,
        text=True,
        env=click_env,
    )
    assert res.returncode == 1 and "SAM3_ROOT directory not found" in res.stderr

    # CLI --seed sam3 without FP5D_SEED env wires SAM3_ROOT and forwards options once
    cli_env = dict(env, SAM3_ROOT=str(sam3_dir), SAM3_CKPT=ckpt)
    cli_env.pop("FP5D_SEED", None)
    argv = subprocess.check_output(
        [ROOT / "scripts/fp5d.sh", "observe", "--seed", "sam3"], text=True, env=cli_env
    ).splitlines()
    assert argv.count("--seed") == 1 and opt(argv, "--seed") == "sam3"
    assert argv.count("--sam3-ckpt") == 1 and opt(argv, "--sam3-ckpt") == ckpt

    # --seed=sam3 form also exports SAM3_ROOT onto PYTHONPATH
    pp_out, _ = subprocess.check_output(
        [ROOT / "scripts/fp5d.sh", "observe", "--seed=sam3"],
        text=True,
        env=dict(cli_env, FP5D_PYTHON=str(py_echo)),
    ).splitlines()
    assert pp_out.split(":")[0] == str(sam3_dir)

    # Last explicit --seed wins over FP5D_SEED and suppresses injected SAM 3 args
    argv = subprocess.check_output(
        [ROOT / "scripts/fp5d.sh", "observe", "--seed=sam3", "--seed", "click"],
        text=True,
        env=dict(cli_env, FP5D_SEED="sam3"),
    ).splitlines()
    assert "--sam3-ckpt" not in argv
    assert opt(argv, "--seed") == "click"

    # CLI --seed sam3 without a SAM 3 checkout fails fast
    res = subprocess.run(
        [ROOT / "scripts/fp5d.sh", "observe", "--seed", "sam3"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 1 and "SAM3_ROOT" in res.stderr

    subprocess.run(["bash", "-n", str(ROOT / "scripts/fp5d.sh")], check=True)


def test_build_predictor_supports_sam2_realtime_and_point_to_pose_layouts(tmp_path, monkeypatch):
    from unitree_dex5s_pen_spin.fp5d.segmentation import build_predictor

    build_mock = Mock(return_value="predictor")
    sam2_pkg = types.ModuleType("sam2")
    sam2_build = types.ModuleType("sam2.build_sam")
    sam2_build.build_sam2_camera_predictor = build_mock
    monkeypatch.setitem(sys.modules, "sam2", sam2_pkg)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", sam2_build)

    # Native segment-anything-2-real-time checkpoint layout
    native_root = tmp_path / "sam2_rt"
    native_ckpt = native_root / "checkpoints/sam2.1_hiera_small.pt"
    native_ckpt.parent.mkdir(parents=True)
    native_ckpt.write_bytes(b"")
    assert build_predictor(native_root, "small") == "predictor"
    assert build_mock.call_args.args == (
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        str(native_ckpt.resolve()),
    )

    # Legacy point-to-pose checkpoint layout
    legacy_root = tmp_path / "p2p"
    legacy_ckpt = legacy_root / "checkpoints/sam2.1/sam2.1_hiera_small.pt"
    legacy_ckpt.parent.mkdir(parents=True)
    legacy_ckpt.write_bytes(b"")
    assert build_predictor(legacy_root, "small") == "predictor"
    assert build_mock.call_args.args == (
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        str(legacy_ckpt.resolve()),
    )


def test_observer_default_seed_is_click_and_auto_seed_preview():
    from unitree_dex5s_pen_spin.fp5d.preview import preview

    cli = [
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
    ]
    args = observer.build_parser().parse_args(cli)
    assert args.seed == "click"
    assert args.palm_radius_m == pytest.approx(0.25)
    assert args.detect_interval == pytest.approx(0.25)
    assert args.preview_port == 0
    assert args.color_align is False
    sam_args = observer.build_parser().parse_args(cli + ["--seed", "sam3"])
    assert sam_args.seed == "sam3"
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 600, dtype=np.uint16)
    panel = preview(rgb, depth, _K(), None, None, "cylinder", "SAM3: searching pen", auto_seed=True)
    assert panel.shape == (576, 968, 3)


def test_stepped_cylinder_geometry_length_and_profile_checks(monkeypatch):
    assert cylinder_geometry("black-ring") == (250.0, None)
    assert cylinder_geometry("pink-ends") == (250.0, None)
    monkeypatch.setitem(
        CYLINDER_GEOMETRY,
        "custom-stepped",
        (252.0, ((86.0, 12.0), (96.0, 14.0), (126.0, 19.5))),
    )
    length, sections = cylinder_geometry("custom-stepped")
    assert length == 252.0
    assert sections == ((86.0, 12.0), (96.0, 14.0), (126.0, 19.5))

    # Invalid stepped section lists fail fast
    for name, bad_sections, match in (
        ("bad-order", ((96.0, 12.0), (86.0, 12.0)), "strictly ascending"),
        ("bad-equal", ((86.0, 12.0), (86.0, 14.0)), "strictly ascending"),
        ("bad-diam", ((86.0, 0.0),), "diameter"),
        ("bad-negative", ((86.0, -2.0),), "diameter"),
        ("bad-empty", (), "must not be empty"),
    ):
        monkeypatch.setitem(CYLINDER_GEOMETRY, name, (250.0, bad_sections))
        with pytest.raises(ValueError, match=match):
            cylinder_geometry(name)

    K = _K()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pose[:3, 3] = [0.0, 0.0, 0.6]  # horizontal shaft along +X at z=600 mm

    # At z=600 mm with fx=600, 1 px == 1 mm -> x in [194, 446] covers ±126 mm
    full_mask = np.zeros((480, 640), dtype=bool)
    full_mask[235:245, 194:446] = True
    full_depth = np.full((480, 640), 600, dtype=np.uint16)
    # Build realistic stepped front surface (barrel r=6, collars r=7, caps r=9.75)
    xs = np.arange(194, 446)
    abs_x = np.abs(xs - 320.0)
    r_surf = np.where(abs_x <= 86.0, 6.0, np.where(abs_x <= 96.0, 7.0, 9.75))
    full_depth[235:245, 194:446] = np.rint(600.0 - r_surf)[None, :].astype(np.uint16)

    est = Mock()
    est.register.return_value = Mock(pose=pose)
    _, out, status = observer.cylinder_pose(
        est, rgb, full_depth, K, full_mask, 19.5, length=length, sections=sections
    )
    assert out is not None and status == "FP"

    # Barrel drifted by 10 mm beyond surface (r=16 mm > 12 mm barrel limit, < 19.5 mm end cap)
    barrel_mask = np.zeros((480, 640), dtype=bool)
    barrel_mask[236:244, 240:400] = True
    barrel_drift_depth = np.full((480, 640), 616, dtype=np.uint16)
    _, out_bad, status_bad = observer.cylinder_pose(
        est, rgb, barrel_drift_depth, K, barrel_mask, 19.5, length=length, sections=sections
    )
    assert out_bad is None and status_bad == "Rejected"

    # End-cap-only visible mask (|z| in [96, 126]) at r=9.75+3=12.75 mm -> accepted by stepped profile
    cap_mask = np.zeros((480, 640), dtype=bool)
    cap_mask[235:245, 194:224] = True
    cap_mask[235:245, 416:446] = True
    cap_depth = np.full((480, 640), 613, dtype=np.uint16)
    _, out_cap, status_cap = observer.cylinder_pose(
        est, rgb, cap_depth, K, cap_mask, 19.5, length=length, sections=sections
    )
    assert out_cap is not None and status_cap == "FP"

    # supported_from_depth: aligned stepped pen passes
    depth_ok = np.zeros((480, 640), dtype=np.uint16)
    depth_ok[235:245, 194:446] = full_depth[235:245, 194:446]
    assert observer.supported_from_depth(
        pose, depth_ok, K, 19.5, length=length, sections=sections
    )

    # supported_from_depth: barrel drifted to 16 mm fails stepped check (uniform 19.5 mm would pass)
    depth_drift = np.zeros((480, 640), dtype=np.uint16)
    depth_drift[236:244, 240:400] = 616
    assert observer.supported_from_depth(pose, depth_drift, K, 19.5, length=length)
    assert not observer.supported_from_depth(
        pose, depth_drift, K, 19.5, length=length, sections=sections
    )

    # supported_from_depth: distractor at 11 px from barrel axis falls outside ~9 px stepped barrel band
    depth_dist = np.zeros((480, 640), dtype=np.uint16)
    depth_dist[236:244, 240:400] = 594  # valid barrel front surface (r=6 mm)
    depth_dist[250:253, 240:400] = 1000  # 10..12 px away from y=240 (outside barrel band)
    assert observer.supported_from_depth(
        pose, depth_dist, K, 19.5, length=length, sections=sections
    )

    # Wider end-cap ROI: scalar barrel diameter would clip the 19.5 mm end-cap band
    depth_wide = np.zeros((480, 640), dtype=np.uint16)
    depth_wide[229:231, 194:220] = 606
    depth_wide[250:252, 194:220] = 606
    assert not observer.supported_from_depth(pose, depth_wide, K, 12.0, length=length)
    assert observer.supported_from_depth(
        pose, depth_wide, K, 12.0, length=length, sections=sections
    )
