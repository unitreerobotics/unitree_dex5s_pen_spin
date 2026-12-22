"""CPU checks for the units, ordering and thresholds exposed by the tracking task."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("isaaclab")

from unitree_dex5s_pen_spin.assets.pen import get_pen_spec
from unitree_dex5s_pen_spin.tasks.pen_spin.config.constants import DEX5S_LINKS
from unitree_dex5s_pen_spin.tasks.pen_spin.contact_layout import HandPenContactBinding
from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import (
    metrics,
    observations,
    rewards,
    terminations,
)


def test_contact_columns_follow_reference_links():
    labels = list(reversed(DEX5S_LINKS))
    values = torch.eye(len(labels)) * 3
    sensor = NS(primary_names=labels, data=NS(found=values))
    binding = HandPenContactBinding(sensor, "cpu")
    torch.testing.assert_close(binding.read(), torch.eye(len(labels)).flip(1))


def test_nominal_and_rescaled_pen_are_independent():
    original = get_pen_spec()
    heavy = get_pen_spec(mass=0.070).compile().body("pen")
    light = original.compile().body("pen")
    assert light.mass.item() == pytest.approx(0.035)
    assert heavy.mass.item() == pytest.approx(0.070)
    assert heavy.inertia == pytest.approx(2 * light.inertia)
    for invalid in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            get_pen_spec(mass=invalid)


def test_position_units_and_termination_boundaries(monkeypatch):
    env = NS()
    errors = torch.tensor([[0.0, 0.0, 0.055], [0.04, 0.04, 0.0]])
    monkeypatch.setattr(metrics, "pen_pos_err", lambda *args: errors)
    torch.testing.assert_close(metrics.pen_pos_err_cm(env), errors.norm(dim=1) * 100)
    assert terminations.pen_pos_out_of_bounds(env).tolist() == [False, True]
    tilt = torch.deg2rad(torch.tensor([64.9, 65.0]))
    monkeypatch.setattr(terminations, "pen_ori_err_rad", lambda *args: tilt)
    assert terminations.pen_tilt_out_of_bounds(env).tolist() == [False, True]


def test_pose_features_bound_translation_and_ignore_roll():
    pose = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    expected = torch.tensor([[0.25, 0.0, 0.0, 1.0, 0.0, 0.0]]).expand(2, -1)
    torch.testing.assert_close(observations.encode_pen_pose(pose), expected)


def test_motor_reward_uses_fixed_caps(monkeypatch):
    selection = NS(name="robot", actuator_ids=[1, 0])
    cfg = NS(params={"asset_cfg": selection})
    env = NS(
        device="cpu",
        scene={"robot": NS(indexing=NS(ctrl_ids=torch.tensor([0, 1])))},
        sim=NS(
            mj_model=NS(
                actuator_trntype=torch.zeros(2, dtype=torch.int32).numpy(),
                actuator_gear=torch.tensor([[1, 0, 0, 0, 0, 0]] * 2).numpy(),
                actuator_forcerange=torch.tensor([[-0.5, 0.5], [-0.2, 0.2]]).numpy(),
                actuator_forcelimited=torch.ones(2, dtype=torch.bool).numpy(),
            )
        ),
        actuator_force_limit=torch.tensor([[0.5, 0.2], [0.4, 0.1]]),
    )
    actual = torch.tensor([[0.25, 0.1], [0.5, 0.0]])
    monkeypatch.setattr(rewards, "actuator_force", lambda env: actual)
    reward = rewards.torque_l2_penalty(cfg, env)
    env.actuator_force_limit.mul_(0.5)
    torch.testing.assert_close(reward(env, selection), torch.tensor([0.5, 1.0]))
