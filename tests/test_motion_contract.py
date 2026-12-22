"""CPU checks for the reference clock, reset hooks and shared curricula."""

from types import SimpleNamespace

import pytest
import torch

from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.curriculum import (
    curriculum_progress,
    linear_schedule,
)


def test_curriculum_named_arguments_and_fallbacks():
    env = SimpleNamespace(common_step_counter=50, max_common_steps=100)
    assert curriculum_progress(env, term_name="missing") == 1.0
    state = {"reset": linear_schedule(env, None, warmup_frac=0.25, rampup_frac=0.75)}
    env.curriculum_manager = SimpleNamespace(_curriculum_state=state)
    assert curriculum_progress(env, term_name="reset", default=0.0) == 0.5
    state["reset"] = {"value": torch.tensor([0.0, 0.5])}
    assert curriculum_progress(env, term_name="reset") == 0.25
    for empty in (None, {}, torch.empty(0)):
        state["reset"] = empty
        assert curriculum_progress(env, term_name="reset", default=0.125) == 0.125
    with pytest.raises(ValueError):
        linear_schedule(env, None, warmup_frac=0.25, rampup_frac=0.25)


@pytest.fixture
def motion(tmp_path, monkeypatch):
    pytest.importorskip("isaaclab")
    import numpy as np

    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import commands

    # A moving three-frame clip followed by a stationary singleton far from its endpoint.
    clips = []
    for name, samples in (("move", [0, 1, 3]), ("still", [100])):
        pose = np.tile([0, 0, 0, 1, 0, 0, 0], (len(samples), 1))
        path = tmp_path / f"{name}.npz"
        np.savez(
            path,
            reference_qpos=np.array(samples)[:, None],
            wrist_pose_w=pose,
            object_pose_w=pose + np.array(samples)[:, None] * [1, 0, 0, 0, 0, 0, 0],
            link_pos_w=np.zeros((len(samples), 1, 3)),
        )
        clips.append(SimpleNamespace(clip_id=name, path=path))
    data = SimpleNamespace(clips=clips, frame_dt=0.5)
    monkeypatch.setattr(commands, "load_dataset", lambda *args, **kwargs: data)
    env = SimpleNamespace(
        num_envs=3,
        device="cpu",
        step_dt=data.frame_dt,
        scene=SimpleNamespace(env_origins=torch.zeros(3, 3)),
        episode_length_buf=torch.tensor([2, 0, 3]),
        termination_manager=SimpleNamespace(
            terminated=torch.tensor([True, False, True]),
            time_outs=torch.zeros(3, dtype=torch.bool),
            get_term=lambda name: torch.tensor([False, False, True]),
        ),
    )
    cfg = commands.PenSpinReferenceCommandCfg(
        joint_names=("joint",),
        link_names=("tip",),
        fixed_wrist_pose_w=(0, 0, 0, 0, 0, 0, 1),
        init_hold_prob=1.0,
        init_hold_s=(1.0, 1.0),
    )
    return cfg.build(env)


def test_clip_edges_and_held_velocity(motion):
    motion.trajectory_ids[:] = torch.tensor([0, 0, 1])
    motion.time_steps[:] = torch.tensor([-1, 12, 0])
    assert motion.frame_ids.tolist() == [0, 2, 3]
    assert motion.joint_pos[:, 0].tolist() == [0.0, 3.0, 100.0]
    assert motion.joint_vel[:, 0].tolist() == [0.0, 4.0, 0.0]
    assert motion.object_linvel_w[:, 0].tolist() == [0.0, 4.0, 0.0]


def test_reset_event_and_command_manager_share_one_draw(motion):
    motion.time_steps[:] = torch.tensor([2, 1, 2])
    motion.trajectory_ids[2] = 1
    rows = torch.tensor([0, 2])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        motion.prepare_reset(rows)
        selected = motion.trajectory_ids.clone()
        state = torch.random.get_rng_state()
        motion._resample_command(rows)
        assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(selected, motion.trajectory_ids)
    assert not motion._reset_prepared.any()
    assert motion.time_steps.tolist() == [-2, 1, -2]
    # Only row zero had a valid failure. Row two was unstable.
    torch.testing.assert_close(motion._sampler.pending, torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
    motion._update_command(rows)
    assert motion.time_steps.tolist() == [-1, 1, -1]
