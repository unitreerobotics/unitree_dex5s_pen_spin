# SPDX-License-Identifier: BSD-3-Clause
"""Run in the README's Isaac Lab environment. No CUDA or camera required."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from unitree_dex5s_pen_spin.fp5d.poses import reference_pose
from unitree_dex5s_pen_spin.rl.policy import ROOT
from unitree_dex5s_pen_spin.tasks.pen_spin.config.constants import (
    TRACKING_CLIP_WRIST_TO_PALM_QUAT,
    TRACKING_JOINT_NAMES,
    TRACKING_LINK_SITE_NAMES,
)
from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset


def test_sampled_frames_in_each_clip_match_command_loader():
    pytest.importorskip("isaaclab")
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.commands import _read_clip

    dataset = load_dataset(ROOT / "data/recipe.json")
    cfg = SimpleNamespace(
        joint_names=TRACKING_JOINT_NAMES,
        link_names=TRACKING_LINK_SITE_NAMES,
        clip_wrist_to_palm_quat=TRACKING_CLIP_WRIST_TO_PALM_QUAT,
    )
    for clip in dataset.clips:
        frames = _read_clip(clip.path, cfg, dataset.frame_dt)["object_pose"]
        for i in (0, len(frames) // 2, len(frames) - 1):
            pose = reference_pose(clip.path.stem, i)
            ref = frames[i].numpy()
            np.testing.assert_allclose(pose[:3], ref[:3], atol=1e-6)
            np.testing.assert_allclose(
                Rotation.from_quat(pose[3:]).as_matrix(), Rotation.from_quat(ref[3:]).as_matrix(), atol=1e-6
            )


def test_live_observation_preserves_reference_and_policy_layout():
    pytest.importorskip("isaaclab")
    import torch

    from unitree_dex5s_pen_spin.viewer import live_observation

    manager = SimpleNamespace(
        active_terms={"policy": ["motion", "joint_pos", "joint_vel", "object_pose", "last_action"]},
        group_obs_term_dim={"policy": [(91,), (22,), (22,), (6,), (22,)]},
    )
    policy = torch.zeros(1, 163)
    pose = torch.tensor([[0.04, 0.08, 0.05, 0, 0, 2**-0.5, 2**-0.5]])
    actual = live_observation(policy, manager, pose, 0.25)
    assert actual.shape == (1, 163)
    assert policy.count_nonzero() == 0
    torch.testing.assert_close(actual[:, :135], policy[:, :135])
    torch.testing.assert_close(actual[:, 141:], policy[:, 141:])
    torch.testing.assert_close(actual[:, 135:138], 0.25 * torch.tanh(pose[:, :3] / 0.25))
    torch.testing.assert_close(actual[:, 138:141], torch.tensor([[0.0, 1.0, 0.0]]))
