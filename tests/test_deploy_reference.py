"""Hardware-free checks for reference clips, kinematics, limits, and clock."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from unitree_dex5s_pen_spin.deploy import config, kinematics
from unitree_dex5s_pen_spin.deploy.obs import encode_pen_pose_6d
from unitree_dex5s_pen_spin.deploy.reference import (
    DEFAULT_RECIPE_PATH,
    REPO_ROOT,
    ClipClock,
    ClipReference,
    compute_reference_signature,
    load_clip_reference,
)
from unitree_dex5s_pen_spin.fp5d.poses import reference_pose
from unitree_dex5s_pen_spin.hand.core.dex5s import DEX5S_JOINT_ORDER
from unitree_dex5s_pen_spin.hand.core.dex5s_limits import joint_limit_values
from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S
from unitree_dex5s_pen_spin.tasks.pen_spin.config.constants import (
    REFERENCE_SITES,
    TRACKING_JOINT_NAMES,
    TRACKING_LINK_SITE_NAMES,
)
from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset

EXACT_REFERENCE_SIGNATURE = (
    "de4a2e44ef4d2aa551dbe2010e95738b7957cad3db0b3e47e1450fcbf8e6d0f7"
)


@pytest.fixture(scope="module")
def clip_002():
    return load_clip_reference("clip_002")


@pytest.fixture(scope="module")
def all_clips():
    dataset = load_dataset(DEFAULT_RECIPE_PATH, verify=False)
    return [load_clip_reference(clip.path.stem) for clip in dataset.clips]


def test_deployment_config_defaults_match_contract():
    deployment = config.DeploymentConfig()
    assert deployment.kp == 2.2
    assert deployment.kd == 0.08
    assert deployment.large_kp is None
    assert deployment.large_kd is None
    assert deployment.return_to_neutral is False
    assert deployment.pose_max_age_s == 0.50
    assert deployment.state_timeout_s == 0.2
    assert deployment.startup_timeout_s == 5.0
    assert deployment.temperature_limit_c == 120.0
    assert deployment.max_target_speed_rad_s == 8.0
    assert deployment.hold_s == 2.0
    assert deployment.hold_ramp_s == 0.2
    assert deployment.hold_max_speed_rad_s == 1.5
    assert deployment.max_tracking_lead_rad == 0.40
    assert deployment.log_path is None
    assert deployment.takeover_tolerance_rad == 0.15
    assert deployment.move_ease_s == 2.0
    assert deployment.neutral_ease_s == 2.0
    assert deployment.placement_max_pos_m == 0.05
    assert deployment.placement_max_shaft_deg == 60.0
    assert deployment.max_loop_overrun_s == 0.1
    assert deployment.neutral_pose_rad.shape == (22,)
    assert np.array_equal(deployment.neutral_pose_rad, config.NEUTRAL_POSE_RAD)
    deployment.neutral_pose_rad[0] = 1.0
    assert config.DeploymentConfig().neutral_pose_rad[0] == 0.0


def test_resolve_motor_gains_applies_proximal_overrides_by_joint_name():
    assert config.DEFAULT_KP == 2.2
    assert config.DEFAULT_KD == 0.08
    assert len(config.PROXIMAL_LARGE_JOINTS) == 8
    assert "right_little_finger_pitch_joint" in config.PROXIMAL_LARGE_JOINTS
    assert config.PROXIMAL_LARGE_JOINTS <= set(DEX5S_JOINT_ORDER)
    kp, kd = config.resolve_motor_gains(
        config.DEFAULT_KP, config.DEFAULT_KD
    )
    assert kp.shape == kd.shape == (22,)
    assert kp.dtype == kd.dtype == np.float64
    np.testing.assert_array_equal(kp, np.full(22, 2.2))
    np.testing.assert_array_equal(kd, np.full(22, 0.08))

    large_kp, large_kd = config.resolve_motor_gains(2.2, 0.08, 3.5, 0.2)
    for index, name in enumerate(DEX5S_JOINT_ORDER):
        if name in config.PROXIMAL_LARGE_JOINTS:
            assert large_kp[index] == 3.5
            assert large_kd[index] == 0.2
        else:
            assert large_kp[index] == 2.2
            assert large_kd[index] == 0.08
    partial_kp, partial_kd = config.resolve_motor_gains(2.2, 0.08, large_kp=3.0)
    index = DEX5S_JOINT_ORDER.index("right_thumb_pitch_joint")
    assert partial_kp[index] == 3.0
    assert partial_kd[index] == 0.08
    assert partial_kp[DEX5S_JOINT_ORDER.index("right_index_finger_yaw_joint")] == 2.2
    little_pitch = DEX5S_JOINT_ORDER.index("right_little_finger_pitch_joint")
    assert partial_kp[little_pitch] == 3.0

    roll1_kp, roll1_kd = config.resolve_motor_gains(
        2.2, 0.08, large_kp=3.0, large_kd=0.2, roll1_kp=2.5, roll1_kd=0.085
    )
    for index, name in enumerate(DEX5S_JOINT_ORDER):
        if name in config.FINGER_ROLL1_JOINTS:
            assert roll1_kp[index] == 2.5
            assert roll1_kd[index] == 0.085
        elif name in config.PROXIMAL_LARGE_JOINTS:
            assert roll1_kp[index] == 3.0
            assert roll1_kd[index] == 0.2
        else:
            assert roll1_kp[index] == 2.2
            assert roll1_kd[index] == 0.08

    solo_kp, solo_kd = config.resolve_motor_gains(2.2, 0.08, roll1_kp=2.5)
    for index, name in enumerate(DEX5S_JOINT_ORDER):
        if name in config.FINGER_ROLL1_JOINTS:
            assert solo_kp[index] == 2.5
            assert solo_kd[index] == 0.08
        else:
            assert solo_kp[index] == 2.2
            assert solo_kd[index] == 0.08

    for bad in (
        (-0.1, 0.08, None, None),
        (2.2, float("nan"), None, None),
        (2.2, 0.08, float("inf"), None),
        (2.2, 0.08, None, -1.0),
        (True, 0.08, None, None),
        (2.2, 0.08, None, None, -0.1, None),
        (2.2, 0.08, None, None, None, float("nan")),
    ):
        with pytest.raises(ValueError):
            config.resolve_motor_gains(*bad)


def test_training_playback_constants():
    assert config.CTRL_HZ == 50
    assert config.CTRL_DT == 0.02
    assert config.OBS_DIM == 163
    assert config.COMMAND_DIM == 91
    assert config.ACTION_SCALE == 0.5
    assert config.RESIDUAL_CLIP == (-0.6, 0.6)
    assert config.ACTION_ALPHA == 0.3
    assert config.JOINT_VEL_SCALE == 0.25
    assert config.PEN_POS_BOUND_M == 0.25
    assert config.INIT_HOLD_S == 1.0
    assert config.INIT_HOLD_TICKS == 50
    assert config.INIT_HOLD_TICKS == round(config.INIT_HOLD_S / config.CTRL_DT)
    assert config.DEFAULT_HOLD_S == 2.0
    assert config.DEFAULT_HOLD_RAMP_S == 0.2
    assert config.DEFAULT_HOLD_MAX_SPEED_RAD_S == 1.5
    assert config.DEFAULT_MAX_TRACKING_LEAD_RAD == 0.40
    assert config.FINGER_ROLL1_JOINTS == frozenset(
        (
            "right_index_finger_roll1_joint",
            "right_middle_finger_roll1_joint",
            "right_ring_finger_roll1_joint",
            "right_little_finger_roll1_joint",
        )
    )
    assert config.FINGER_ROLL1_JOINTS <= config.PROXIMAL_LARGE_JOINTS
    assert kinematics.USD_SHA256 == PRODUCTION_DEX5S.usd_sha256
    assert kinematics.USD_SHA256 == (
        "c1f1ad036fc641be49c5e4161d3d2f82ed47853f2d1d2cdcab68e98804571a92"
    )


def test_wire_joint_order_and_index_mapping():
    wire = config.WIRE_JOINT_ORDER
    assert len(wire) == 22
    assert set(wire) == set(DEX5S_JOINT_ORDER)
    assert wire[:12] == tuple(
        f"right_{finger}_finger_{joint}_joint"
        for finger in ("index", "middle", "ring")
        for joint in ("roll1", "yaw", "roll2", "roll3")
    )
    assert wire[12:17] == tuple(
        f"right_little_finger_{joint}_joint"
        for joint in ("pitch", "roll1", "yaw", "roll2", "roll3")
    )
    assert wire[17:] == tuple(
        f"right_thumb_{joint}_joint"
        for joint in ("pitch", "roll", "yaw1", "yaw2", "yaw3")
    )
    for model_index, name in enumerate(DEX5S_JOINT_ORDER):
        wire_index = config.JOINT_TO_WIRE_INDEX[model_index]
        assert wire[wire_index] == name
        assert config.WIRE_TO_MODEL_INDEX[wire_index] == model_index
    assert sorted(config.JOINT_TO_WIRE_INDEX) == list(range(22))
    assert sorted(config.WIRE_TO_MODEL_INDEX) == list(range(22))
    assert config.FLIPPED_JOINTS == (
        "right_thumb_pitch_joint",
        "right_little_finger_pitch_joint",
        "right_little_finger_roll1_joint",
    )
    assert set(config.FLIPPED_JOINTS) <= set(DEX5S_JOINT_ORDER)


def test_load_command_limits_intersects_fitted_and_usd_limits():
    limits = config.load_command_limits()
    assert limits.shape == (22, 2)
    assert limits.dtype == np.float64
    reference_rad, scales, scaled_limits = config.load_joint_parameters()
    assert reference_rad.shape == scales.shape == scaled_limits.shape == (22, 2)
    expected_lower = np.maximum(
        scaled_limits[:, 0], kinematics.USD_JOINT_LIMITS_RAD[:, 0]
    )
    expected_upper = np.minimum(
        scaled_limits[:, 1], kinematics.USD_JOINT_LIMITS_RAD[:, 1]
    )
    assert np.all(limits[:, 0] >= expected_lower)
    assert np.all(limits[:, 1] <= expected_upper)
    assert np.all(limits[:, 0] - expected_lower < 1e-6)
    assert np.all(expected_upper - limits[:, 1] < 1e-6)
    assert np.all(limits[:, 0] < limits[:, 1])
    for index in range(len(DEX5S_JOINT_ORDER)):
        lower = limits[index, 0]
        upper = limits[index, 1]
        assert float(np.float32(upper)) <= round(upper, 6)
        assert float(np.float32(lower)) >= round(lower, 6)
    thumb_roll = DEX5S_JOINT_ORDER.index("right_thumb_roll_joint")
    assert limits[thumb_roll, 1] <= 0.13
    for name in config.FINGER_ROLL1_JOINTS:
        index = DEX5S_JOINT_ORDER.index(name)
        if name == "right_little_finger_roll1_joint":
            assert limits[index, 1] <= 0.05
        else:
            assert limits[index, 0] >= -0.05
    # Unscaled baseline limits coincide with the production USD limits; verify
    # intersection clamps any fitted range exceeding the USD limits too.
    assert np.all(limits[:, 0] >= kinematics.USD_JOINT_LIMITS_RAD[:, 0])
    assert np.all(limits[:, 1] <= kinematics.USD_JOINT_LIMITS_RAD[:, 1])
    computed = joint_limit_values(reference_rad, scales)
    np.testing.assert_allclose(computed, scaled_limits, rtol=1e-12, atol=1e-12)


def test_load_command_limits_rejects_invalid_parameters(tmp_path):
    payload = json.loads(PRODUCTION_DEX5S.parameters_path.read_text())
    cases = []
    bad_schema = json.loads(json.dumps(payload))
    bad_schema["schema"] = "other_schema"
    cases.append(bad_schema)
    bad_mode = json.loads(json.dumps(payload))
    bad_mode["joint_limit_scale_mode"] = "other_mode"
    cases.append(bad_mode)
    missing_joint = json.loads(json.dumps(payload))
    missing_joint["joints"] = missing_joint["joints"][:-1]
    cases.append(missing_joint)
    bad_limits = json.loads(json.dumps(payload))
    bad_limits["joints"][0]["joint_limits_rad"] = [
        bad_limits["joints"][0]["joint_limits_rad"][1],
        bad_limits["joints"][0]["joint_limits_rad"][0],
    ]
    cases.append(bad_limits)
    bad_scale = json.loads(json.dumps(payload))
    bad_scale["joints"][0]["fitted"]["joint_lower_limit_scale"] = -1.0
    cases.append(bad_scale)
    inconsistent = json.loads(json.dumps(payload))
    inconsistent["joints"][0]["joint_limits_rad"][1] += 0.05
    cases.append(inconsistent)

    for index, case in enumerate(cases):
        path = tmp_path / f"bad_{index}.json"
        path.write_text(json.dumps(case))
        with pytest.raises(ValueError):
            config.load_command_limits(path)


def test_reference_clip_shapes_components_and_bounds(clip_002):
    reference = clip_002
    assert reference.clip_id == "clip_002"
    assert reference.frame_dt == config.CTRL_DT == 0.02
    count = len(reference.joint_pos)
    assert count == 880
    assert reference.joint_pos.shape == (count, 22)
    assert reference.object_pose.shape == (count, 7)
    assert reference.pen_features.shape == (count, 6)
    assert reference.link_pos.shape == (count, 21, 3)
    assert reference.command.shape == (count, config.COMMAND_DIM)
    for array in (
        reference.joint_pos,
        reference.object_pose,
        reference.pen_features,
        reference.link_pos,
        reference.command,
    ):
        assert array.dtype == np.float32
        assert np.isfinite(array).all()
    np.testing.assert_array_equal(reference.command[:, :22], reference.joint_pos)
    np.testing.assert_array_equal(reference.command[:, 22:28], reference.pen_features)
    np.testing.assert_array_equal(
        reference.command[:, 28:], reference.link_pos.reshape(count, -1)
    )
    expected_features = np.stack(
        [encode_pen_pose_6d(pose, config.PEN_POS_BOUND_M) for pose in reference.object_pose]
    )
    np.testing.assert_array_equal(reference.pen_features, expected_features)
    assert np.abs(reference.pen_features[:, :3]).max() <= config.PEN_POS_BOUND_M + 1e-7
    np.testing.assert_allclose(
        np.linalg.norm(reference.pen_features[:, 3:], axis=1), 1.0, atol=1e-5
    )
    np.testing.assert_allclose(
        np.linalg.norm(reference.object_pose[:, 3:], axis=1), 1.0, atol=1e-5
    )
    reference_rad, scales, _ = config.load_joint_parameters()
    clip_limits = joint_limit_values(
        reference_rad.astype(np.float32), scales.astype(np.float32)
    )
    assert np.all(reference.joint_pos >= clip_limits[:, 0])
    assert np.all(reference.joint_pos <= clip_limits[:, 1])


def test_reference_clip_retargets_flipped_joints_and_clamps(clip_002, tmp_path):
    dataset = load_dataset(DEFAULT_RECIPE_PATH, verify=False)
    selected = next(clip for clip in dataset.clips if clip.path.stem == "clip_002")
    with np.load(selected.path, allow_pickle=False) as archive:
        raw = archive["reference_qpos"].astype(np.float32)
    signs = np.array(
        [-1.0 if name in config.FLIPPED_JOINTS else 1.0 for name in DEX5S_JOINT_ORDER],
        dtype=np.float32,
    )
    reference_rad, scales, _ = config.load_joint_parameters()
    limits = joint_limit_values(
        reference_rad.astype(np.float32), scales.astype(np.float32)
    )
    retargeted = (raw * signs).astype(np.float32)
    expected = np.where(
        retargeted < limits[:, 0],
        limits[:, 0],
        np.where(retargeted > limits[:, 1], limits[:, 1], retargeted),
    ).astype(np.float32)
    np.testing.assert_array_equal(clip_002.joint_pos, expected)
    for name in config.FLIPPED_JOINTS:
        index = DEX5S_JOINT_ORDER.index(name)
        changed = raw[:, index] * signs[index]
        unclamped = (changed > limits[index, 0]) & (changed < limits[index, 1])
        assert unclamped.any()
        np.testing.assert_array_equal(
            clip_002.joint_pos[unclamped, index], changed[unclamped]
        )
        np.testing.assert_array_equal(
            clip_002.joint_pos[unclamped, index], -raw[unclamped, index]
        )
    # Exercise both lower and upper clamping explicitly with tightened joint-limit scales.
    tight_payload = json.loads(PRODUCTION_DEX5S.parameters_path.read_text(encoding="utf-8"))
    for row in tight_payload["joints"]:
        ref = np.asarray(row["joint_limits_reference_rad"], dtype=np.float64)
        row["fitted"]["joint_lower_limit_scale"] = 0.4
        row["fitted"]["joint_upper_limit_scale"] = 0.4
        row["joint_limits_rad"] = joint_limit_values(ref, np.array([0.4, 0.4])).tolist()
    tight_path = tmp_path / "tight_sysid.json"
    tight_path.write_text(json.dumps(tight_payload), encoding="utf-8")
    tight_clip = load_clip_reference("clip_002", parameters_path=tight_path)
    tight_ref, tight_scales, _ = config.load_joint_parameters(tight_path)
    tight_limits = joint_limit_values(
        tight_ref.astype(np.float32), tight_scales.astype(np.float32)
    )
    lower_hit = retargeted < tight_limits[:, 0]
    upper_hit = retargeted > tight_limits[:, 1]
    assert lower_hit.sum() > 0 and upper_hit.sum() > 0
    np.testing.assert_array_equal(
        tight_clip.joint_pos[lower_hit],
        np.broadcast_to(tight_limits[:, 0], raw.shape)[lower_hit],
    )
    np.testing.assert_array_equal(
        tight_clip.joint_pos[upper_hit],
        np.broadcast_to(tight_limits[:, 1], raw.shape)[upper_hit],
    )


def test_palm_frame_object_pose_matches_fp5d_reference_pose(clip_002):
    for frame in (0, 1, 137, len(clip_002.joint_pos) // 2, len(clip_002.joint_pos) - 1):
        expected = reference_pose("clip_002", frame)
        pose = clip_002.object_pose[frame]
        np.testing.assert_allclose(pose[:3], expected[:3], atol=1e-6)
        np.testing.assert_allclose(
            Rotation.from_quat(pose[3:]).as_matrix(),
            Rotation.from_quat(expected[3:]).as_matrix(),
            atol=1e-6,
        )
    other = load_clip_reference("clip_001")
    for frame in (0, len(other.joint_pos) - 1):
        expected = reference_pose("clip_001", frame)
        pose = other.object_pose[frame]
        np.testing.assert_allclose(pose[:3], expected[:3], atol=1e-6)
        np.testing.assert_allclose(
            Rotation.from_quat(pose[3:]).as_matrix(),
            Rotation.from_quat(expected[3:]).as_matrix(),
            atol=1e-6,
        )


def test_reference_loader_rejects_unknown_clip_and_accepts_group_id():
    with pytest.raises(ValueError):
        load_clip_reference("clip_999")
    group_qualified = load_clip_reference("pen_spin/clip_001")
    assert group_qualified.clip_id == "clip_001"


def test_reference_loader_does_not_depend_on_hashlib_file_digest(monkeypatch, clip_002):
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    reference = load_clip_reference("clip_002")
    assert reference.clip_id == "clip_002"
    np.testing.assert_array_equal(reference.joint_pos, clip_002.joint_pos)


def test_reference_loader_rejects_checksum_mismatch(tmp_path):
    shutil.copy2(DEFAULT_RECIPE_PATH, tmp_path / "recipe.json")
    shutil.copytree(DEFAULT_RECIPE_PATH.parent / "pen_spin", tmp_path / "pen_spin")
    tampered = tmp_path / "pen_spin" / "clip_001.npz"
    tampered.write_bytes(tampered.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_clip_reference(
            "clip_002",
            recipe_path=tmp_path / "recipe.json",
            clips_root=tmp_path,
        )


def test_reference_signature_matches_starts_manifest(all_clips):
    starts = json.loads((REPO_ROOT / "data" / "starts.json").read_text())
    assert starts["joint_names"] == list(DEX5S_JOINT_ORDER)
    assert starts["reference_signature"] == EXACT_REFERENCE_SIGNATURE
    assert [clip.clip_id for clip in all_clips] == [
        "clip_001",
        "clip_002",
        "clip_004",
        "clip_005",
        "clip_006",
        "clip_007",
        "clip_008",
        "clip_009",
        "clip_010",
        "clip_011",
    ]
    assert compute_reference_signature(all_clips) == starts["reference_signature"]
    assert compute_reference_signature(all_clips) == EXACT_REFERENCE_SIGNATURE
    assert [len(clip.joint_pos) for clip in all_clips] == [
        471,
        880,
        675,
        645,
        703,
        643,
        666,
        673,
        666,
        680,
    ]


def test_compute_reference_signature_hashes_joint_pose_links_and_ends():
    clips = [
        ClipReference(
            clip_id="a",
            joint_pos=np.zeros((2, 22), dtype=np.float32),
            object_pose=np.zeros((2, 7), dtype=np.float32),
            pen_features=np.zeros((2, 6), dtype=np.float32),
            link_pos=np.zeros((2, 21, 3), dtype=np.float32),
            command=np.zeros((2, 91), dtype=np.float32),
        ),
        ClipReference(
            clip_id="b",
            joint_pos=np.ones((3, 22), dtype=np.float32),
            object_pose=np.ones((3, 7), dtype=np.float32),
            pen_features=np.ones((3, 6), dtype=np.float32),
            link_pos=np.ones((3, 21, 3), dtype=np.float32),
            command=np.ones((3, 91), dtype=np.float32),
        ),
    ]
    digest = hashlib.sha256()
    for field in ("joint_pos", "object_pose", "link_pos"):
        digest.update(np.concatenate([getattr(clip, field) for clip in clips]).tobytes())
    digest.update(np.array([2, 5], dtype=np.int64).tobytes())
    assert compute_reference_signature(clips) == digest.hexdigest()
    with pytest.raises(ValueError):
        compute_reference_signature([])


def test_kinematics_reference_tips_at_zero_matches_reference_sites():
    assert kinematics.JOINT_NAMES == TRACKING_JOINT_NAMES == DEX5S_JOINT_ORDER
    assert kinematics.SITE_NAMES == TRACKING_LINK_SITE_NAMES
    assert kinematics.SITE_LINKS == tuple(
        REFERENCE_SITES[name][0] for name in TRACKING_LINK_SITE_NAMES
    )
    tips = kinematics.reference_tips(np.zeros((3, 22)))
    assert tips.shape == (3, 21, 3)
    assert tips.dtype == np.float32
    source = np.array(
        [REFERENCE_SITES[name][1] for name in TRACKING_LINK_SITE_NAMES],
        dtype=np.float64,
    )
    for row in tips:
        assert np.abs(row.astype(np.float64) - source).max() < 1e-6
    np.testing.assert_array_equal(tips[0], tips[1])
    with pytest.raises(ValueError):
        kinematics.reference_tips(np.zeros((2, 21)))
    with pytest.raises(ValueError):
        kinematics.reference_tips(np.full((1, 22), np.nan))


def test_kinematics_constants_match_tracked_usd():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    usd_path = Path(PRODUCTION_DEX5S.usd_path)
    assert hashlib.sha256(usd_path.read_bytes()).hexdigest() == kinematics.USD_SHA256
    stage = Usd.Stage.Open(str(usd_path))
    assert str(stage.GetDefaultPrim().GetPath()) == "/Dex5sRightHand"

    parsed = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        position0 = joint.GetLocalPos0Attr().Get()
        rotation0 = joint.GetLocalRot0Attr().Get()
        position1 = joint.GetLocalPos1Attr().Get()
        rotation1 = joint.GetLocalRot1Attr().Get()
        parsed[prim.GetName()] = {
            "parent": joint.GetBody0Rel().GetTargets()[0].name,
            "child": joint.GetBody1Rel().GetTargets()[0].name,
            "axis": joint.GetAxisAttr().Get(),
            "p0": tuple(float(value) for value in position0),
            "q0": tuple(
                float(value)
                for value in (rotation0.GetReal(), *rotation0.GetImaginary())
            ),
            "p1": tuple(float(value) for value in position1),
            "q1": tuple(
                float(value)
                for value in (rotation1.GetReal(), *rotation1.GetImaginary())
            ),
            "limits": (
                float(joint.GetLowerLimitAttr().Get()),
                float(joint.GetUpperLimitAttr().Get()),
            ),
        }
    assert set(parsed) == set(kinematics.JOINT_NAMES) and len(parsed) == 22

    def homogeneous(position, quaternion_wxyz):
        w, x, y, z = np.asarray(quaternion_wxyz, dtype=np.float64)
        norm = np.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )
        matrix[:3, 3] = position
        return matrix

    for index, name in enumerate(kinematics.JOINT_NAMES):
        row = parsed[name]
        assert kinematics.JOINT_PARENTS[index] == row["parent"]
        assert kinematics.JOINT_CHILDREN[index] == row["child"]
        assert row["axis"] == "X"
        np.testing.assert_array_equal(kinematics.JOINT_AXES[index], [1.0, 0.0, 0.0])
        np.testing.assert_array_equal(kinematics.J0_POSITION[index], row["p0"])
        np.testing.assert_array_equal(kinematics.J0_QUAT_WXYZ[index], row["q0"])
        np.testing.assert_array_equal(kinematics.J1_POSITION[index], row["p1"])
        np.testing.assert_array_equal(kinematics.J1_QUAT_WXYZ[index], row["q1"])
        np.testing.assert_allclose(
            kinematics.USD_JOINT_LIMITS_RAD[index],
            np.deg2rad(np.array(row["limits"], dtype=np.float64)),
            atol=1e-12,
            rtol=0.0,
        )
        expected_j0 = homogeneous(row["p0"], row["q0"])
        expected_j1 = homogeneous(row["p1"], row["q1"])
        expected_j1_inv = np.eye(4)
        expected_j1_inv[:3, :3] = expected_j1[:3, :3].T
        expected_j1_inv[:3, 3] = -expected_j1[:3, :3].T @ expected_j1[:3, 3]
        np.testing.assert_allclose(kinematics.J0[index], expected_j0, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(
            kinematics.J1_INV[index], expected_j1_inv, atol=1e-12, rtol=0.0
        )


def _direct_usd_fk(parsed):
    """Independent double-precision FK directly from the parsed USD joint frames."""

    def rotation_from_wxyz(quaternion):
        w, x, y, z = np.asarray(quaternion, dtype=np.float64)
        norm = np.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.array(
            (
                (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
                (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
                (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
            ),
            dtype=np.float64,
        )

    children = {}
    for name, row in parsed.items():
        children.setdefault(row["parent"], []).append(name)
    order = []

    def visit(link):
        for name in children.get(link, []):
            order.append(name)
            visit(parsed[name]["child"])

    visit("right_palm_link")
    assert len(order) == 22
    frames = {}
    for name, row in parsed.items():
        j0 = np.eye(4)
        j0[:3, :3] = rotation_from_wxyz(row["q0"])
        j0[:3, 3] = row["p0"]
        j1 = np.eye(4)
        j1[:3, :3] = rotation_from_wxyz(row["q1"])
        j1[:3, 3] = row["p1"]
        frames[name] = (j0, j1)

    def poses_for(q_by_name):
        poses = {"right_palm_link": np.eye(4)}
        for name in order:
            row = parsed[name]
            j0, j1 = frames[name]
            angle = q_by_name.get(name, 0.0)
            c, s = np.cos(angle), np.sin(angle)
            rotation_x = np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))
            j1_inv = np.eye(4)
            j1_inv[:3, :3] = j1[:3, :3].T
            j1_inv[:3, 3] = -j1[:3, :3].T @ j1[:3, 3]
            joint_rotation = np.eye(4)
            joint_rotation[:3, :3] = rotation_x
            poses[row["child"]] = poses[row["parent"]] @ j0 @ joint_rotation @ j1_inv
        return poses

    return poses_for


def test_reference_tips_matches_direct_usd_forward_kinematics():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(PRODUCTION_DEX5S.usd_path))
    parsed = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        position0 = joint.GetLocalPos0Attr().Get()
        rotation0 = joint.GetLocalRot0Attr().Get()
        position1 = joint.GetLocalPos1Attr().Get()
        rotation1 = joint.GetLocalRot1Attr().Get()
        parsed[prim.GetName()] = {
            "parent": joint.GetBody0Rel().GetTargets()[0].name,
            "child": joint.GetBody1Rel().GetTargets()[0].name,
            "p0": tuple(float(value) for value in position0),
            "q0": tuple(
                float(value)
                for value in (rotation0.GetReal(), *rotation0.GetImaginary())
            ),
            "p1": tuple(float(value) for value in position1),
            "q1": tuple(
                float(value)
                for value in (rotation1.GetReal(), *rotation1.GetImaginary())
            ),
        }
    poses_for = _direct_usd_fk(parsed)
    site_names = list(TRACKING_LINK_SITE_NAMES)
    source = {
        name: np.asarray(REFERENCE_SITES[name][1], dtype=np.float64)
        for name in site_names
    }
    zero_poses = poses_for({})
    offsets = {}
    for name in site_names:
        link = REFERENCE_SITES[name][0]
        pose = zero_poses[link]
        offsets[name] = pose[:3, :3].T @ (source[name] - pose[:3, 3])

    rng = np.random.default_rng(23)
    q_batch = np.vstack(
        (
            np.zeros((1, 22)),
            rng.uniform(-0.6, 0.6, size=(5, 22)),
            rng.uniform(-0.05, 0.05, size=(3, 22)),
        )
    ).astype(np.float32)
    expected = np.empty((len(q_batch), 21, 3), dtype=np.float64)
    for row_index, row in enumerate(q_batch):
        poses = poses_for(
            {
                name: float(row[index])
                for index, name in enumerate(kinematics.JOINT_NAMES)
            }
        )
        palm = poses["right_palm_link"]
        for site_index, name in enumerate(site_names):
            pose = poses[REFERENCE_SITES[name][0]]
            world = pose[:3, :3] @ offsets[name] + pose[:3, 3]
            expected[row_index, site_index] = palm[:3, :3].T @ (world - palm[:3, 3])
    actual = kinematics.reference_tips(q_batch).astype(np.float64)
    error = np.abs(actual - expected)
    assert error.max() < 1e-6
    assert error.max() < 1e-7


def test_clip_clock_matches_playback_hold_and_end_clamp():
    length = 10
    hold = config.INIT_HOLD_TICKS
    clock = ClipClock(length, hold_ticks=hold)
    assert clock.total_ticks == hold + length - 1
    for tick in range(hold):
        assert clock.frame_at(tick) == 0
    for frame in range(1, length):
        assert clock.frame_at(hold + frame - 1) == frame
    assert clock.frame_at(clock.total_ticks) == length - 1
    assert clock.frame_at(10**6) == length - 1
    assert clock.frame_at(-1) == 0

    sequence = []
    while not clock.done:
        sequence.append(clock.step())
    assert len(sequence) == hold + length - 1
    assert sequence == [0] * hold + list(range(1, length))
    assert clock.done
    assert clock.step() == length - 1
    assert clock.done

    clock.reset()
    assert not clock.done
    assert clock.tick == 0
    assert clock.frame == 0
    assert clock.step() == 0

    short = ClipClock(1, hold_ticks=4)
    assert [short.step() for _ in range(4)] == [0, 0, 0, 0]
    assert short.done

    custom = ClipClock(3, hold_ticks=1)
    assert [custom.step() for _ in range(custom.total_ticks)] == [0, 1, 2]
    for invalid in ((0, 1), (5, 0), (5, -1)):
        with pytest.raises(ValueError):
            ClipClock(*invalid)
