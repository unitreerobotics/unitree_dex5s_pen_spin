"""CPU checks for orig5 power."""

from types import SimpleNamespace as NS

import pytest
import torch

from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import transitions


def test_uniform_camera_error_distribution():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        offset, axis, angle = transitions.uniform_pose_noise(
            torch.zeros(16384, 3), (-0.002, 0.002), (-0.015, 0.015)
        )
    torch.testing.assert_close(axis.norm(dim=-1), torch.ones_like(angle))
    for samples in (offset / 0.002, angle / 0.015, axis):
        assert samples.abs().max() <= 1.0
        assert samples.mean(0).abs().max() < 0.02
        assert (samples.square().mean(0) - 1 / 3).abs().max() < 0.02


def test_camera_bias_persists_and_only_resets_selected_rows():
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.policy import observation_groups
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.pose_tracker import PoseTrackerObs

    tracker = PoseTrackerObs(observation_groups()["policy"].object_pose, NS(num_envs=8, device="cpu"))
    bias = tracker._bias_pos.clone()
    rotation = tracker._bias_quat.clone()
    pose = torch.zeros(8, 7)
    pose[:, 6] = 1.0
    first, second = tracker._apply_noise(pose), tracker._apply_noise(pose)
    assert not torch.equal(first, second)
    assert (first[:, :3] - bias).abs().max() <= 0.002001
    torch.testing.assert_close(tracker._bias_pos, bias)
    torch.testing.assert_close(tracker._bias_quat, rotation)
    tracker.reset(torch.tensor([0]))
    torch.testing.assert_close(tracker._bias_pos[1:], bias[1:])
    torch.testing.assert_close(tracker._bias_quat[1:], rotation[1:])
    assert not torch.equal(tracker._bias_pos[0], bias[0])


def test_dropout_and_burst_cap():
    holding = torch.tensor([False, False, True, True, True])
    ticks = torch.tensor([0, 0, 1, 39, 40])
    draw = torch.tensor([0.02, 0.04, 0.8, 0.7, 0.01])
    assert transitions.dropout_step(holding, ticks, draw, 0.05, 40, 0.78).tolist() == [
        True,
        True,
        False,
        True,
        False,
    ]
    assert transitions.dropout_step(holding, ticks, draw, 0.03, 40, 0.78).tolist() == [
        True,
        False,
        False,
        True,
        False,
    ]


def test_freeze_cannot_retrigger_on_expiry():
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.actions import RandomJointFreeze

    assert [transitions.freeze_duration(1, 5, x) for x in (0.0, 0.5, 1.0)] == [1, 3, 5]
    freeze = RandomJointFreeze()
    freeze.cfg = NS(
        mask_prob=1.0, mask_duration_min=2, mask_duration_max=2, mask_num_dofs=3, mask_curriculum_term=None
    )
    freeze.num_envs, freeze.action_dim, freeze.device = 3, 22, "cpu"
    freeze._raw_actions = torch.zeros(3, 22)
    freeze._init_action_mask()
    for expected in (2, 1, 0, 2):
        freeze._update_action_mask()
        assert freeze._mask_remaining.tolist() == [expected] * 3
        assert freeze._mask_dofs.sum(1).tolist() == [3 if expected else 0] * 3
    freeze._reset_action_mask(torch.tensor([1]))
    assert freeze._mask_active.tolist() == [True, False, True]


def test_imagined_freeze_resumes_from_replayed_state():
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.rl.pen import PenMDP

    mdp = object.__new__(PenMDP)
    mdp.action_cfg = NS(
        mask_prob=1.0, mask_duration_min=2, mask_duration_max=2, mask_num_dofs=3, mask_curriculum_term=None
    )
    mdp.alpha, mdp.action_scale, mdp.residual_clip = 1.0, 1.0, None
    action = torch.ones(1, 5, requires_grad=True)
    zeros = torch.zeros_like(action)
    mdp.reference = lambda memory: (zeros,)
    memory = dict(
        age=torch.ones(1, 1),
        c1=zeros,
        prev_target=zeros,
        mask_active=torch.ones(1, 1),
        mask_remaining=torch.tensor([[2.0]]),
        mask=torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0]]),
    )
    _, target = mdp.control_target(action, memory, zeros)
    assert target.tolist() == [[1.0, 0.0, 0.0, 1.0, 0.0]]
    target.sum().backward()
    torch.testing.assert_close(action.grad, target)
    _, released = mdp.control_target(action, memory, zeros)
    torch.testing.assert_close(released, action)
    assert not memory["mask_active"].any()


def test_pen_pulse_warmup_decay_and_partial_reset():
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.environment import (
        dex5s_pen_spin_env_cfg,
    )

    cfg = dex5s_pen_spin_env_cfg().events["pen_wrench_dr"]
    cfg.params["asset_cfg"].body_ids = [0]
    output = {}
    asset = NS(
        data=NS(
            body_mass=NS(torch=torch.tensor([[0.04], [0.08]])),
            body_inertia=NS(torch=torch.eye(3).reshape(1, 1, 9).repeat(2, 1, 1)),
            body_link_quat_w=NS(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).repeat(2, 1, 1)),
        ),
        permanent_wrench_composer=NS(set_forces_and_torques_index=output.update),
    )
    env = NS(
        num_envs=2,
        device="cpu",
        step_dt=0.02,
        episode_length_buf=torch.tensor([49, 50]),
        scene={"object": asset},
        sim=NS(cfg=NS(gravity=(0.0, 0.0, -10.0))),
        curriculum_manager=NS(_curriculum_state={"disturbance_curriculum": {"value": 1.0}}),
    )
    pulse = cfg.func(cfg, env)
    pulse(env, None, **cfg.params)
    assert not output["forces"][0].any()
    strength = output["forces"][1].norm()
    assert 0.8 <= strength <= 1.6
    torch.testing.assert_close(output["torques"][1].norm(), strength / 1.6 * 375)
    env.episode_length_buf += 1
    pulse(env, None, **cfg.params)
    assert 0 < output["forces"][1].norm() < strength
    pulse.reset(torch.tensor([1]))
    assert pulse._phase_active.tolist() == [True, False]
    assert not pulse._torque[1].any() and not pulse._force[1].any()


def test_orig5_power_recipe():
    import json
    from pathlib import Path

    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.environment import (
        dex5s_pen_spin_env_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.training import verify_hand_assets

    config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    verify_hand_assets(config)
    task = dex5s_pen_spin_env_cfg(config)
    assert (config["seed"], config["num_envs"], config["max_iterations"]) == (42, 8192, 20000)
    assert (task.sim.timestep, task.decimation) == (0.005, 4)
    for group in ("policy", "critic"):
        assert task.observations[group].joint_vel.scale == 0.25
    tracker = task.observations["policy"].object_pose.params
    assert tracker["dropout_prob"] == 0.05
    assert tracker["rollout_dropout_prob"] == 0.03
    assert tracker["dropout_continue_prob"] == 0.78
    assert tracker["max_dropout_ticks"] == 40
    assert task.actions["joint_pos"].mask_prob == 0.06
    assert task.commands["motion"].adaptive_sampling_bin_seconds == 0.5
    assert task.events["pen_wrench_dr"].func.__name__ == "PenWrench"
    assert task.events["fingertip_random_force"].func.__name__ == "FingertipForce"
    assert task.rewards["torque"].weight == -0.8
    assert task.rewards["mech_power"].weight == -0.2
    assert task.rewards["torque_excess"].weight == -2.0
    assert task.rewards["torque_excess"].params["threshold"] == 0.85
    with pytest.raises(ValueError, match="energy_reward"):
        dex5s_pen_spin_env_cfg(dict(config, energy_reward="invalid"))


def test_power_motion_inputs():
    import hashlib
    import json
    from pathlib import Path

    from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset

    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config.json").read_text())
    dataset = load_dataset(root / config["recipe_path"], root=root / config["clips_root"])
    ids = [clip.clip_id for clip in dataset.clips]
    assert ids == [f"pen_spin/clip_{i:03d}" for i in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11)]
    assert dataset.frame_dt == 1 / config["control_hz"]
    library = (root / config["dex5s_start_library"]).read_bytes()
    assert hashlib.sha256(library).hexdigest() == config["dex5s_start_library_sha256"]
    starts = json.loads(library)["train"]
    assert len(starts) == 27
    assert {row["clip"] for row in starts} == set(ids)
