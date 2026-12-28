"""Hardware-free checks for deployment observation encoding."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from unitree_dex5s_pen_spin.deploy import config, obs


def test_pen_pose_encoder_uses_bounded_position_and_local_x_axis():
    position = np.array([0.04, 0.08, 0.05], dtype=np.float32)
    quaternion = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    encoded = obs.encode_pen_pose_6d(np.r_[position, quaternion])
    assert encoded.shape == (6,)
    assert encoded.dtype == np.float32
    np.testing.assert_allclose(
        encoded[:3], config.PEN_POS_BOUND_M * np.tanh(position / config.PEN_POS_BOUND_M), atol=1e-6
    )
    np.testing.assert_allclose(encoded[3:], [1.0, 0.0, 0.0], atol=1e-6)


def test_pen_pose_encoder_matches_training_float32_formula():
    position = np.array([0.07, -0.11, 0.04], dtype=np.float64)
    quaternion = np.array([0.1, -0.2, 0.3, np.sqrt(1.0 - 0.14)], dtype=np.float64)
    encoded = obs.encode_pen_pose_6d(np.r_[position, quaternion])
    assert encoded.dtype == np.float32

    bound = np.float32(config.PEN_POS_BOUND_M)
    pos32 = position.astype(np.float32)
    expected_center = (np.tanh(pos32 / bound) * bound).astype(np.float32)
    np.testing.assert_array_equal(encoded[:3], expected_center)

    values = quaternion.astype(np.float32)
    norm = np.sqrt(np.sum(values * values, dtype=np.float32))
    unit_quaternion = (values / norm).astype(np.float32)
    xyz = unit_quaternion[:3]
    scalar = unit_quaternion[3]
    unit = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def cross(left, right):
        return np.array(
            (
                left[1] * right[2] - left[2] * right[1],
                left[2] * right[0] - left[0] * right[2],
                left[0] * right[1] - left[1] * right[0],
            ),
            dtype=np.float32,
        )

    tangent = cross(xyz, unit) * np.float32(2.0)
    expected_axis = (unit + scalar * tangent + cross(xyz, tangent)).astype(np.float32)
    np.testing.assert_array_equal(encoded[3:], expected_axis)


def test_pen_pose_encoder_normalizes_quaternion_and_ignores_roll():
    position = np.array([5.0, 0.0, 0.0], dtype=np.float64)
    angle = 0.7
    roll_about_x = np.array([np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2)])
    plain = obs.encode_pen_pose_6d(np.r_[position, 0.0, 0.0, 0.0, 1.0])
    rolled = obs.encode_pen_pose_6d(np.r_[position, roll_about_x * 3.0])
    np.testing.assert_allclose(plain, rolled, atol=1e-6)
    np.testing.assert_allclose(plain[:3], [config.PEN_POS_BOUND_M, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(plain[3:], [1.0, 0.0, 0.0], atol=1e-6)


def test_pen_pose_encoder_tracks_quaternion_rotation_matrix_column():
    rng = np.random.default_rng(7)
    for _ in range(8):
        quaternion = rng.standard_normal(4)
        position = rng.uniform(-0.3, 0.3, size=3)
        encoded = obs.encode_pen_pose_6d(np.r_[position, quaternion])
        expected_axis = Rotation.from_quat(quaternion).as_matrix()[:, 0]
        np.testing.assert_allclose(encoded[3:], expected_axis, atol=1e-6)
        assert np.linalg.norm(encoded[3:]) == pytest.approx(1.0, abs=1e-6)


def test_pen_pose_encoder_accepts_position_and_quaternion_pair():
    pose = np.array([0.02, -0.03, 0.04, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
    pair = obs.encode_pen_pose_6d((pose[:3], pose[3:]))
    direct = obs.encode_pen_pose_6d(pose)
    np.testing.assert_array_equal(pair, direct)
    np.testing.assert_allclose(direct[3:], [0.0, 1.0, 0.0], atol=1e-6)


def test_pen_position_axis_encoder_normalizes_and_matches_pose_encoder():
    position = np.array([0.03, 0.11, 0.06])
    target_axis = np.array([0.0, 0.6, 0.8])
    rotation_axis = np.cross([1.0, 0.0, 0.0], target_axis)
    rotation_axis /= np.linalg.norm(rotation_axis)
    quaternion = Rotation.from_rotvec(rotation_axis * np.pi / 2).as_quat()
    from_axis = obs.encode_pen_position_axis_6d(position, [0.0, 3.0, 4.0])
    from_pose = obs.encode_pen_pose_6d(np.r_[position, quaternion])
    np.testing.assert_allclose(from_axis[3:], target_axis, atol=1e-6)
    np.testing.assert_allclose(from_axis, from_pose, atol=1e-6)
    custom_bound = obs.encode_pen_position_axis_6d(
        position, [1.0, 0.0, 0.0], bound_m=0.5
    )
    np.testing.assert_allclose(custom_bound[:3], 0.5 * np.tanh(position / 0.5), atol=1e-6)


def test_observation_slices_match_training_layout():
    command = np.arange(config.COMMAND_DIM, dtype=np.float32) * 0.01
    joint_pos = np.linspace(-0.2, 0.3, 22, dtype=np.float32)
    joint_vel = np.linspace(-0.4, 0.5, 22, dtype=np.float32)
    pen_features = np.array([0.01, 0.02, 0.03, 0.6, 0.0, 0.8], dtype=np.float32)
    last_action = np.linspace(-1.0, 1.0, 22, dtype=np.float32)

    observation = obs.build_policy_observation(
        command, joint_pos, joint_vel, pen_features, last_action
    )
    assert observation.shape == (config.OBS_DIM,)
    assert observation.dtype == np.float32
    np.testing.assert_array_equal(observation[0:91], command)
    np.testing.assert_array_equal(observation[91:113], joint_pos)
    np.testing.assert_array_equal(
        observation[113:135], joint_vel * np.float32(config.JOINT_VEL_SCALE)
    )
    np.testing.assert_array_equal(observation[135:141], pen_features)
    np.testing.assert_array_equal(observation[141:163], last_action)


def test_observation_accepts_raw_pen_pose_and_matches_viewer_formula():
    command = np.zeros(config.COMMAND_DIM, dtype=np.float32)
    joint_pos = np.zeros(22, dtype=np.float32)
    joint_vel = np.ones(22, dtype=np.float32) * 0.4
    last_action = np.zeros(22, dtype=np.float32)
    pose = np.array(
        [0.04, 0.08, 0.05, 0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32
    )
    observation = obs.build_policy_observation(
        command, joint_pos, joint_vel, pose, last_action
    )
    np.testing.assert_allclose(
        observation[135:138], 0.25 * np.tanh(pose[:3] / 0.25), atol=1e-6
    )
    np.testing.assert_allclose(observation[138:141], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(observation[113:135], 0.4 * 0.25, atol=1e-7)


def test_observation_and_encoders_reject_invalid_inputs():
    with pytest.raises(ValueError):
        obs.encode_pen_pose_6d(np.zeros(6))
    with pytest.raises(ValueError):
        obs.encode_pen_pose_6d(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        obs.encode_pen_pose_6d(np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    with pytest.raises(ValueError):
        obs.encode_pen_position_axis_6d([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        obs.encode_pen_position_axis_6d([0.0, np.inf, 0.0], [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        obs.encode_pen_pose_6d(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), bound_m=0.0)

    command = np.zeros(config.COMMAND_DIM, dtype=np.float32)
    joint_pos = np.zeros(22, dtype=np.float32)
    joint_vel = np.zeros(22, dtype=np.float32)
    last_action = np.zeros(22, dtype=np.float32)
    pen = np.zeros(6, dtype=np.float32)
    pen[3] = 1.0
    with pytest.raises(ValueError):
        obs.build_policy_observation(
            np.zeros(90, dtype=np.float32), joint_pos, joint_vel, pen, last_action
        )
    with pytest.raises(ValueError):
        obs.build_policy_observation(
            command, np.zeros(21, dtype=np.float32), joint_vel, pen, last_action
        )
    with pytest.raises(ValueError):
        obs.build_policy_observation(
            command, joint_pos, np.zeros(22, dtype=np.float32)[:-1], pen, last_action
        )
    with pytest.raises(ValueError):
        obs.build_policy_observation(
            command, joint_pos, joint_vel, np.zeros(5, dtype=np.float32), last_action
        )
    bad = joint_pos.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        obs.build_policy_observation(command, bad, joint_vel, pen, last_action)
    bad_pen = pen.copy()
    bad_pen[3] = np.inf
    with pytest.raises(ValueError):
        obs.build_policy_observation(
            command, joint_pos, joint_vel, bad_pen, last_action
        )
