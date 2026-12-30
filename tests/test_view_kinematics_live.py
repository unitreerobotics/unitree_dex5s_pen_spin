"""Pure protocol, state, and geometry checks for view_kinematics.py live mirror."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import view_kinematics as vk

ROOT = Path(__file__).resolve().parents[1]
CLIP_PATH = ROOT / "data/pen_spin/clip_002.npz"


def _pose_message(position, quaternion_wxyz, timestamp=10.0, **extra):
    message = {
        "frame": "palm_link",
        "quat_order": "wxyz",
        "pose": [*position, *quaternion_wxyz],
        "timestamp": timestamp,
    }
    message.update(extra)
    return message


def test_resolve_clip_name_exact_and_basename():
    names = ["speed_0p6/clip_002", "speed_0p6/clip_003", "clip_010"]
    assert vk.resolve_clip_name(names, "clip_010") == "clip_010"
    assert vk.resolve_clip_name(names, "speed_0p6/clip_002") == "speed_0p6/clip_002"
    assert vk.resolve_clip_name(names, "clip_002") == "speed_0p6/clip_002"
    assert vk.resolve_clip_name(names, None) == names[0]
    assert vk.resolve_clip_name(["clip_001", "clip_002"], "clip_002") == "clip_002"
    with pytest.raises(ValueError):
        vk.resolve_clip_name(names, "clip_999")
    with pytest.raises(ValueError):
        vk.resolve_clip_name(names, "")
    with pytest.raises(ValueError):
        vk.resolve_clip_name([], "clip_002")
    with pytest.raises(ValueError):
        vk.resolve_clip_name(["a/clip_002", "b/clip_002"], "clip_002")


def test_parse_pose_packet_primary_and_legacy_formats():
    packet = vk.parse_pose_packet(
        json.dumps(_pose_message([0.01, -0.02, 0.03], [1.0, 0.0, 0.0, 0.0], 12.5))
    )
    np.testing.assert_allclose(packet.position, [0.01, -0.02, 0.03])
    np.testing.assert_allclose(packet.quaternion_wxyz, [1.0, 0.0, 0.0, 0.0])
    assert packet.timestamp == 12.5
    np.testing.assert_allclose(packet.pose_wxyz, [0.01, -0.02, 0.03, 1, 0, 0, 0])

    # Non-unit quaternions are normalized.
    normalized = vk.parse_pose_packet(
        _pose_message([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0], 1.0)
    )
    np.testing.assert_allclose(normalized.quaternion_wxyz, [0.0, 0.0, 0.0, 1.0])

    # Bytes input.
    raw = json.dumps(_pose_message([1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 0.0], 2.0)).encode()
    assert vk.parse_pose_packet(raw).timestamp == 2.0

    # Legacy FP5D observer packet layout.
    legacy = vk.parse_pose_packet(
        {
            "frame": "palm_link",
            "quaternion_order": "wxyz",
            "valid": True,
            "pen": {"position": [0.1, 0.2, 0.3], "quaternion": [0.0, 0.0, 0.0, 1.0]},
            "timestamp": 7.0,
        }
    )
    np.testing.assert_allclose(legacy.position, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(legacy.quaternion_wxyz, [0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "mutation",
    [
        {"frame": "camera"},
        {"quat_order": "xyzw"},
        {"pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]},
        {"pose": [0.0, 0.0, math.nan, 1.0, 0.0, 0.0, 0.0]},
        {"pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        {"pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0j]},
        {"timestamp": math.inf},
        {"timestamp": None},
        {"valid": False},
    ],
)
def test_parse_pose_packet_rejects_invalid(mutation):
    message = _pose_message([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0)
    message.update(mutation)
    with pytest.raises(ValueError):
        vk.parse_pose_packet(message)


def test_parse_pose_packet_rejects_missing_fields_and_bad_json():
    message = _pose_message([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0)
    del message["timestamp"]
    with pytest.raises(ValueError):
        vk.parse_pose_packet(message)
    message = _pose_message([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0)
    del message["quat_order"]
    with pytest.raises(ValueError):
        vk.parse_pose_packet(message)
    message = _pose_message([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0)
    del message["pose"]
    with pytest.raises(ValueError):
        vk.parse_pose_packet(message)
    with pytest.raises(ValueError):
        vk.parse_pose_packet("{not json")
    with pytest.raises(ValueError):
        vk.parse_pose_packet(b"\xff\xfe")
    with pytest.raises(ValueError):
        vk.parse_pose_packet([1, 2, 3])


def test_is_inactive_pose_packet():
    inactive = json.dumps(
        {
            "frame": "palm_link",
            "quaternion_order": "wxyz",
            "valid": False,
            "mode": "NoMask",
            "timestamp": 1.0,
        }
    )
    assert vk.is_inactive_pose_packet(inactive)
    assert vk.is_inactive_pose_packet(inactive.encode())
    assert not vk.is_inactive_pose_packet(
        _pose_message([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0)
    )
    assert not vk.is_inactive_pose_packet(
        json.dumps({"frame": "camera", "valid": False, "timestamp": 1.0})
    )
    assert not vk.is_inactive_pose_packet(json.dumps({"frame": "palm_link"}))
    assert not vk.is_inactive_pose_packet("{not json")
    assert not vk.is_inactive_pose_packet(b"\xff\xfe")
    assert not vk.is_inactive_pose_packet([1, 2, 3])


def test_parse_frame_broadcast_optional_q_and_clip_resolution():
    clip_names = ["speed_0p6/clip_002", "speed_0p6/clip_003"]
    broadcast = vk.parse_frame_broadcast(
        json.dumps(
            {
                "clip": "clip_002",
                "phase": "TRACK",
                "frame": 17,
                "timestamp": 5.5,
                "q": list(np.linspace(-0.5, 0.5, vk.JOINT_COUNT)),
            }
        ),
        clip_names,
    )
    assert broadcast.clip == "speed_0p6/clip_002"
    assert broadcast.phase == "TRACK"
    assert broadcast.frame == 17
    assert broadcast.timestamp == 5.5
    assert broadcast.q.shape == (vk.JOINT_COUNT,)
    np.testing.assert_allclose(broadcast.q, np.linspace(-0.5, 0.5, vk.JOINT_COUNT))

    no_q = vk.parse_frame_broadcast(
        b'{"clip":"clip_003","phase":"HOLD","frame":0,"timestamp":1.0}',
        clip_names,
    )
    assert no_q.clip == "speed_0p6/clip_003"
    assert no_q.q is None

    default_phase = vk.parse_frame_broadcast(
        {"clip": "clip_003", "frame": 2, "timestamp": 1.0}, clip_names
    )
    assert default_phase.phase == ""


@pytest.mark.parametrize(
    "mutation",
    [
        {"clip": "clip_999"},
        {"clip": ""},
        {"clip": 5},
        {"frame": -1},
        {"frame": 1.5},
        {"frame": True},
        {"frame": "2"},
        {"timestamp": math.nan},
        {"phase": 3},
        {"q": [0.0] * (vk.JOINT_COUNT - 1)},
        {"q": [math.nan] * vk.JOINT_COUNT},
        {"q": ["bad"] * vk.JOINT_COUNT},
    ],
)
def test_parse_frame_broadcast_rejects_invalid(mutation):
    message = {
        "clip": "clip_002",
        "phase": "TRACK",
        "frame": 1,
        "timestamp": 1.0,
        "q": [0.0] * vk.JOINT_COUNT,
    }
    message.update(mutation)
    with pytest.raises(ValueError):
        vk.parse_frame_broadcast(message, ["clip_002"])


def test_parse_frame_broadcast_rejects_missing_and_bad_json():
    with pytest.raises(ValueError):
        vk.parse_frame_broadcast({"clip": "clip_002", "frame": 1}, ["clip_002"])
    with pytest.raises(ValueError):
        vk.parse_frame_broadcast({"frame": 1, "timestamp": 1.0}, ["clip_002"])
    with pytest.raises(ValueError):
        vk.parse_frame_broadcast("not json", ["clip_002"])
    with pytest.raises(ValueError):
        vk.parse_frame_broadcast("[]", ["clip_002"])


def test_palm_pose_wxyz_to_world_basic_transform():
    palm_rot = Rotation.from_euler("z", 90.0, degrees=True)
    palm_pos = np.array([1.0, 2.0, 3.0])
    # 90 deg about palm Y maps pen local X onto palm -Z?  R_y(90): x -> -z.
    pen_rot_local = Rotation.from_euler("y", 90.0, degrees=True)
    quat_xyzw = pen_rot_local.as_quat()
    pose_wxyz = np.array(
        [0.0, 0.0, 0.1, quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]]
    )
    pos_w, rot_w = vk.palm_pose_wxyz_to_world(pose_wxyz, palm_pos, palm_rot)
    np.testing.assert_allclose(pos_w, palm_pos + palm_rot.apply([0.0, 0.0, 0.1]))
    np.testing.assert_allclose(
        rot_w.as_matrix(), (palm_rot * pen_rot_local).as_matrix(), atol=1e-12
    )
    np.testing.assert_allclose(
        vk.pen_shaft_axis_world(rot_w), rot_w.apply([1.0, 0.0, 0.0])
    )


@pytest.mark.parametrize(
    "pose",
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [math.nan, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
)
def test_palm_pose_wxyz_to_world_rejects_invalid_pose(pose):
    with pytest.raises(ValueError):
        vk.palm_pose_wxyz_to_world(
            pose, np.zeros(3), Rotation.identity()
        )


def test_palm_pose_wxyz_to_world_rejects_invalid_palm_inputs():
    pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        vk.palm_pose_wxyz_to_world(pose, np.zeros(2), Rotation.identity())
    with pytest.raises(ValueError):
        vk.palm_pose_wxyz_to_world(pose, np.zeros(3), np.eye(3))


def test_pen_cylinder_axis_alignment_with_pen_local_x():
    align = vk._quat_wxyz_to_rot(np.asarray(vk.PEN_X_TO_Z_QUAT_WXYZ, dtype=np.float64))
    np.testing.assert_allclose(align.apply([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-12)
    pen_rot = Rotation.from_euler("xyz", [20.0, -35.0, 70.0], degrees=True)
    world_axis = pen_rot.apply(align.apply([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(world_axis, vk.pen_shaft_axis_world(pen_rot), atol=1e-12)


def test_live_pen_matches_ghost_reference_geometry():
    clip = vk.load_clip("clip_002", CLIP_PATH, 0.02)
    from unitree_dex5s_pen_spin.deploy.reference import load_clip_reference

    reference = load_clip_reference("clip_002")
    assert clip.num_frames == len(reference.joint_pos)

    # Mounted reference palm pose is the fixed wrist mount.
    np.testing.assert_allclose(clip.palm_pos[0], vk.FIXED_WRIST_POS)
    np.testing.assert_allclose(
        clip.palm_rot[0].as_matrix(),
        vk.PALM_WORLD_ROT.as_matrix(),
        atol=1e-12,
    )

    for idx in (0, 1, 17, 123, clip.num_frames - 1):
        palm_relative = reference.object_pose[idx]
        quat_xyzw = np.asarray(palm_relative[3:], dtype=np.float64)
        quat_wxyz = np.array(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
            dtype=np.float64,
        )
        pose_wxyz = np.concatenate((palm_relative[:3], quat_wxyz))
        for palm_pos, palm_rot in (
            (clip.palm_pos[idx], clip.palm_rot[idx]),
            (vk.FIXED_WRIST_POS, vk.PALM_WORLD_ROT),
        ):
            pen_pos_w, pen_rot_w = vk.palm_pose_wxyz_to_world(
                pose_wxyz, palm_pos, palm_rot
            )
            np.testing.assert_allclose(
                pen_pos_w, clip.pen_pos[idx], atol=1e-6, rtol=0.0
            )
            np.testing.assert_allclose(
                pen_rot_w.as_matrix(),
                clip.pen_rot[idx].as_matrix(),
                atol=1e-6,
                rtol=0.0,
            )
            np.testing.assert_allclose(
                vk.pen_shaft_axis_world(pen_rot_w),
                clip.pen_rot[idx].apply([1.0, 0.0, 0.0]),
                atol=1e-6,
                rtol=0.0,
            )


def test_reorder_joint_q():
    q = np.arange(vk.JOINT_COUNT, dtype=np.float64)
    names = [f"j{i}" for i in range(vk.JOINT_COUNT)]
    np.testing.assert_allclose(vk.reorder_joint_q(q, names, names), q)
    reversed_names = list(reversed(names))
    np.testing.assert_allclose(
        vk.reorder_joint_q(q, names, reversed_names), q[::-1]
    )
    with pytest.raises(ValueError):
        vk.reorder_joint_q(q[:5], names, names)
    with pytest.raises(ValueError):
        vk.reorder_joint_q(q, names, reversed_names[:-1])
    q_bad = q.copy()
    q_bad[0] = math.nan
    with pytest.raises(ValueError):
        vk.reorder_joint_q(q_bad, names, names)


def _pose_packet(position, quaternion_wxyz, timestamp=1.0):
    return vk.parse_pose_packet(
        _pose_message(position, quaternion_wxyz, timestamp)
    )


def test_live_mirror_state_clip_following_and_manual_override():
    state = vk.LiveMirrorState(["clip_001", "clip_002"])
    assert state.active_clip == "clip_001"
    assert state.frame == 0
    assert state.ghost_clip_frame() == ("clip_001", 0)
    assert state.phase == ""
    assert state.broadcast_idle(0.0)

    first = vk.FrameBroadcast(
        clip="clip_002", phase="TRACK", frame=42, timestamp=10.0
    )
    state.apply_broadcast(first, now_mono=0.1)
    assert state.active_clip == "clip_002"
    assert state.frame == 42
    assert state.phase == "TRACK"
    assert state.ghost_clip_frame() == ("clip_002", 42)
    assert not state.broadcast_idle(0.4)
    assert state.broadcast_idle(0.61)

    # Manual selection is rejected while broadcasts are fresh.
    assert not state.manual_select_clip("clip_001", now_mono=0.4)
    assert state.active_clip == "clip_002"
    assert not state.manual_select_clip("clip_001", now_mono=0.6)
    assert state.active_clip == "clip_002"

    # Idle for more than 0.5 s allows manual selection.
    assert state.manual_select_clip("clip_001", now_mono=0.7)
    assert state.active_clip == "clip_001"
    assert state.frame == 0

    # A fresh broadcast switches back automatically.
    second = vk.FrameBroadcast(
        clip="clip_002", phase="HOLD", frame=3, timestamp=11.0
    )
    state.apply_broadcast(second, now_mono=0.8)
    assert state.active_clip == "clip_002"
    assert state.frame == 3
    assert state.phase == "HOLD"

    with pytest.raises(ValueError):
        state.apply_broadcast(
            vk.FrameBroadcast(
                clip="clip_999", phase="TRACK", frame=0, timestamp=1.0
            ),
            now_mono=1.0,
        )


def test_live_mirror_state_pose_freshness():
    state = vk.LiveMirrorState(["clip_001"], pose_max_age=0.5)
    assert state.pose_age_s(0.0) == math.inf
    assert state.pose_wxyz(0.0) is None
    assert state.pose_timestamp is None

    packet = _pose_packet([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0], 100.0)
    state.apply_pose(packet, now_mono=1.0)
    np.testing.assert_allclose(
        state.pose_wxyz(1.0), [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]
    )
    assert state.pose_age_s(1.25) == pytest.approx(0.25)
    assert state.pose_fresh(1.5)
    assert state.pose_wxyz(1.5) is not None
    assert not state.pose_fresh(1.51)
    assert state.pose_wxyz(1.51) is None
    assert state.pose_age_s(1.6) == pytest.approx(0.6)
    assert state.pose_timestamp == 100.0

    # Zero age does not go negative on monotonic clock jitter.
    state.apply_pose(packet, now_mono=2.0)
    assert state.pose_age_s(1.9) == 0.0


def test_live_mirror_state_hand_source_priority_and_expiry():
    state = vk.LiveMirrorState(["clip_001"], hand_timeout_s=0.5)
    q_broadcast = np.linspace(-0.1, 0.1, vk.JOINT_COUNT)
    q_dds = np.linspace(0.2, 0.4, vk.JOINT_COUNT)
    broadcast = vk.parse_frame_broadcast(
        {
            "clip": "clip_001",
            "phase": "TRACK",
            "frame": 5,
            "timestamp": 1.0,
            "q": list(q_broadcast),
        },
        ["clip_001"],
    )
    state.apply_broadcast(broadcast, now_mono=1.0)
    source, q = state.hand_q(1.1)
    assert source == "broadcast"
    np.testing.assert_allclose(q, q_broadcast)
    assert state.hand_q(1.2)[0] == "broadcast"
    assert state.hand_q(1.51) == ("idle", None)
    assert state.hand_source(1.51) == "idle"

    # DDS has priority while fresh.
    state.apply_dds_q(q_dds, now_mono=1.2)
    source, q = state.hand_q(1.3)
    assert source == "DDS"
    np.testing.assert_allclose(q, q_dds)
    assert state.hand_source(1.3) == "DDS"

    # After DDS expires the slower broadcast q is still usable until its expiry.
    broadcast2 = vk.parse_frame_broadcast(
        {
            "clip": "clip_001",
            "phase": "TRACK",
            "frame": 6,
            "timestamp": 1.4,
            "q": list(q_broadcast),
        },
        ["clip_001"],
    )
    state.apply_broadcast(broadcast2, now_mono=1.4)
    source, _ = state.hand_q(1.71)
    assert source == "broadcast"
    assert state.hand_source(1.91) == "idle"

    # A broadcast without q stops broadcast hand tracking.
    no_q = vk.FrameBroadcast(
        clip="clip_001", phase="TRACK", frame=7, timestamp=2.0
    )
    state.apply_broadcast(no_q, now_mono=2.0)
    assert state.hand_q(2.0) == ("idle", None)

    with pytest.raises(ValueError):
        state.apply_dds_q(np.zeros(vk.JOINT_COUNT - 1), now_mono=2.0)
    bad = np.zeros(vk.JOINT_COUNT)
    bad[3] = math.nan
    with pytest.raises(ValueError):
        state.apply_dds_q(bad, now_mono=2.0)


def test_live_mirror_state_validation_and_hud_text():
    with pytest.raises(ValueError):
        vk.LiveMirrorState([])
    with pytest.raises(ValueError):
        vk.LiveMirrorState(["clip_001"], pose_max_age=0.0)
    with pytest.raises(ValueError):
        vk.LiveMirrorState(["clip_001"], pose_max_age=math.inf)
    with pytest.raises(ValueError):
        vk.LiveMirrorState(["clip_001"], initial_clip="clip_999")

    state = vk.LiveMirrorState(
        ["clip_001", "clip_002"], initial_clip="clip_002", pose_max_age=0.5
    )
    state.apply_broadcast(
        vk.FrameBroadcast(
            clip="clip_002",
            phase="TRACK",
            frame=12,
            timestamp=3.0,
            q=np.zeros(vk.JOINT_COUNT),
        ),
        now_mono=1.0,
    )
    initial = state.hud_text(1.1)
    assert "clip: clip_002" in initial
    assert "phase: TRACK" in initial
    assert "frame: 12" in initial
    assert "pose age: n/a" in initial
    assert "hand source: broadcast" in initial

    state.apply_pose(
        _pose_packet([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 4.0),
        now_mono=1.0,
    )
    fresh = state.hud_text(1.2)
    assert "pose age: 200 ms" in fresh
    assert "stale" not in fresh

    stale = state.hud_text(1.7)
    assert "pose age: 700 ms (stale)" in stale


def test_usd_loader_and_forward_kinematics():
    pytest.importorskip("pxr")
    children, meshes = vk.load_usd_kinematics(vk.DEFAULT_USD)
    assert vk.PALM_BODY_NAME in children
    assert meshes

    clip = vk.load_clip("clip_002", CLIP_PATH, 0.02)
    joint_index = {name: i for i, name in enumerate(clip.joint_names)}
    poses = vk.forward_kinematics(
        children,
        clip.qpos[0],
        joint_index,
        clip.palm_pos[0],
        clip.palm_rot[0],
    )
    assert vk.PALM_BODY_NAME in poses
    assert len(poses) > 1
    mesh_links = {link_name for link_name, *_ in meshes}
    assert mesh_links <= set(poses)
    for position, rotation in poses.values():
        assert position.shape == (3,)
        assert np.isfinite(position).all()
        assert isinstance(rotation, Rotation)
        assert np.isfinite(rotation.as_matrix()).all()


def test_live_hz_default_is_30():
    assert vk.DEFAULT_LIVE_HZ == 30.0
    assert vk.HUD_UPDATE_PERIOD_S == 0.25


def _tracker_inputs(**overrides):
    inputs = {
        "show_ghost_hand": True,
        "show_ghost_pen": True,
        "active_clip": "clip_001",
        "frame": 0,
        "q_hand": np.zeros(vk.JOINT_COUNT),
        "pose_wxyz": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "phase": "TRACK",
        "hand_source": "broadcast",
        "pose_presence_state": "fresh",
        "hud_text": "hud 0",
    }
    inputs.update(overrides)
    return inputs


def test_live_render_tracker_first_tick_and_identical_tick():
    tracker = vk.LiveRenderTracker()
    diff = tracker.update(0.0, **_tracker_inputs())
    assert diff.update_ghost_hand_pose
    assert diff.update_ghost_hand_visible
    assert diff.update_ghost_pen_pose
    assert diff.update_ghost_pen_visible
    assert diff.update_hand_pose
    assert diff.update_live_pen_pose
    assert diff.update_live_pen_visible
    assert diff.update_hud
    assert diff.needs_scene_update

    # Only the HUD text age changes within the throttle window: skip everything.
    diff = tracker.update(0.05, **_tracker_inputs(hud_text="hud 50"))
    assert not diff.needs_scene_update
    assert not diff.update_hud


def test_live_render_tracker_pose_only_update():
    tracker = vk.LiveRenderTracker()
    tracker.update(0.0, **_tracker_inputs())
    moved = np.array([0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    diff = tracker.update(0.01, **_tracker_inputs(pose_wxyz=moved))
    assert diff.update_live_pen_pose
    assert not diff.update_live_pen_visible
    assert not diff.update_hand_pose
    assert not diff.update_ghost_hand_pose
    assert not diff.update_ghost_hand_visible
    assert not diff.update_ghost_pen_pose
    assert not diff.update_ghost_pen_visible
    assert not diff.update_hud


def test_live_render_tracker_pen_stale_then_fresh():
    tracker = vk.LiveRenderTracker()
    tracker.update(0.0, **_tracker_inputs())

    diff = tracker.update(
        0.6, **_tracker_inputs(pose_wxyz=None, pose_presence_state="stale")
    )
    assert diff.update_live_pen_visible
    assert not diff.update_live_pen_pose
    assert diff.update_hud
    assert diff.needs_scene_update

    fresh = np.array([0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    diff = tracker.update(
        0.7, **_tracker_inputs(pose_wxyz=fresh, pose_presence_state="fresh")
    )
    assert diff.update_live_pen_visible
    assert diff.update_live_pen_pose
    assert diff.update_hud
    assert not diff.update_hand_pose
    assert not diff.update_ghost_hand_pose
    assert not diff.update_ghost_pen_pose


def test_live_render_tracker_ghost_hand_toggle_refreshes():
    tracker = vk.LiveRenderTracker()
    tracker.update(0.0, **_tracker_inputs())

    diff = tracker.update(0.01, **_tracker_inputs(show_ghost_hand=False))
    assert diff.update_ghost_hand_visible
    assert not diff.update_ghost_hand_pose
    assert not diff.update_ghost_pen_pose
    assert not diff.update_ghost_pen_visible

    # Frames advance while the ghost hand is hidden.
    diff = tracker.update(
        0.02, **_tracker_inputs(show_ghost_hand=False, frame=3)
    )
    assert not diff.update_ghost_hand_visible
    assert not diff.update_ghost_hand_pose
    assert diff.update_ghost_pen_pose
    assert not diff.update_hand_pose

    diff = tracker.update(0.03, **_tracker_inputs(frame=3))
    assert diff.update_ghost_hand_visible
    assert diff.update_ghost_hand_pose
    assert not diff.update_ghost_pen_pose
    assert not diff.update_hand_pose

    diff = tracker.update(0.04, **_tracker_inputs(frame=3))
    assert not diff.needs_scene_update


def test_live_render_tracker_ghost_pen_toggle_refreshes():
    tracker = vk.LiveRenderTracker()
    tracker.update(0.0, **_tracker_inputs())

    diff = tracker.update(0.01, **_tracker_inputs(show_ghost_pen=False))
    assert diff.update_ghost_pen_visible
    assert not diff.update_ghost_pen_pose
    assert not diff.update_ghost_hand_pose

    diff = tracker.update(
        0.02, **_tracker_inputs(show_ghost_pen=False, frame=4)
    )
    assert not diff.update_ghost_pen_visible
    assert not diff.update_ghost_pen_pose
    assert diff.update_ghost_hand_pose
    assert not diff.update_hand_pose

    diff = tracker.update(0.03, **_tracker_inputs(frame=4))
    assert diff.update_ghost_pen_visible
    assert diff.update_ghost_pen_pose
    assert not diff.update_ghost_hand_pose
    assert not diff.update_hand_pose


def test_live_render_tracker_hand_q_and_clip_frame_updates():
    tracker = vk.LiveRenderTracker()
    tracker.update(0.0, **_tracker_inputs())

    q = np.ones(vk.JOINT_COUNT)
    diff = tracker.update(0.01, **_tracker_inputs(q_hand=q))
    assert diff.update_hand_pose
    assert not diff.update_ghost_hand_pose
    assert not diff.update_ghost_pen_pose
    assert not diff.update_live_pen_pose
    assert not diff.update_hud

    # Live hand q unchanged while the ghost frame advances: only ghosts update.
    diff = tracker.update(0.02, **_tracker_inputs(q_hand=q, frame=5))
    assert diff.update_ghost_hand_pose
    assert diff.update_ghost_pen_pose
    assert not diff.update_hand_pose
    assert not diff.update_live_pen_pose
    assert diff.update_hud

    # Idle hand: q_hand changes to clip.qpos[0], so the real hand updates too.
    idle_q = np.full(vk.JOINT_COUNT, 0.25)
    diff = tracker.update(0.03, **_tracker_inputs(q_hand=idle_q, frame=6))
    assert diff.update_ghost_hand_pose
    assert diff.update_ghost_pen_pose
    assert diff.update_hand_pose

    # Changing the active clip invalidates the hand even with identical q values.
    diff = tracker.update(
        0.04, **_tracker_inputs(active_clip="clip_002", q_hand=idle_q, frame=0)
    )
    assert diff.update_hand_pose
    assert diff.update_ghost_hand_pose
    assert diff.update_ghost_pen_pose


def test_live_render_tracker_hud_structural_and_throttled_updates():
    tracker = vk.LiveRenderTracker()
    diff = tracker.update(0.0, **_tracker_inputs(hud_text="age 0 ms"))
    assert diff.update_hud

    # Age-only ticks within the period are skipped.
    diff = tracker.update(0.10, **_tracker_inputs(hud_text="age 100 ms"))
    assert not diff.update_hud
    diff = tracker.update(0.20, **_tracker_inputs(hud_text="age 200 ms"))
    assert not diff.update_hud

    # After the period elapses, a changed HUD string is pushed once.
    diff = tracker.update(0.25, **_tracker_inputs(hud_text="age 250 ms"))
    assert diff.update_hud
    diff = tracker.update(0.30, **_tracker_inputs(hud_text="age 250 ms"))
    assert not diff.update_hud
    diff = tracker.update(0.40, **_tracker_inputs(hud_text="age 250 ms"))
    assert not diff.update_hud

    # Structural changes push immediately regardless of the period.
    for overrides in (
        {"active_clip": "clip_002"},
        {"phase": "HOLD"},
        {"frame": 9},
        {"hand_source": "DDS"},
        {"pose_presence_state": "stale", "pose_wxyz": None},
    ):
        before = dict(_tracker_inputs(active_clip="clip_002"))
        before.update(overrides)
        diff = tracker.update(0.41, **before)
        assert diff.update_hud

    # Same structural state, age text changed, period elapsed -> push.
    stale = _tracker_inputs(
        active_clip="clip_002",
        frame=9,
        hand_source="DDS",
        pose_presence_state="stale",
        pose_wxyz=None,
        hud_text="age 500 ms (stale)",
    )
    diff = tracker.update(0.70, **stale)
    assert diff.update_hud
    diff = tracker.update(0.75, **stale)
    assert not diff.update_hud


@pytest.mark.parametrize(
    ("argv", "missing"),
    [
        (["view_kinematics.py"], "viser"),
        (["view_kinematics.py", "--live"], "zmq"),
    ],
)
def test_missing_optional_viewer_dependency_exits_cleanly(
    monkeypatch, capsys, argv, missing
):
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == missing:
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(vk.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        vk.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert missing in err
    assert "optional" in err
    assert "scripts/fp5d.sh" in err
    assert "scripts/deploy.sh" in err
