"""Observation layout shared with saved policies and the imagined rollout."""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.noise import UniformNoiseCfg

from unitree_dex5s_pen_spin.backend.terms import SceneEntityCfg, observation_group

from ..mdp import observations
from ..mdp.pose_tracker import PoseTrackerObs
from .constants import (
    TRACKING_JOINT_NAMES,
    TRACKING_LINK_SITE_NAMES,
    TRACKING_PALM_BODY_NAME,
)

JOINT_POS_NOISE = 0.012
JOINT_VEL_NOISE = 0.04


def finger_joint_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=TRACKING_JOINT_NAMES, preserve_order=True)


def link_site_cfg() -> SceneEntityCfg:
    return SceneEntityCfg("robot", site_names=TRACKING_LINK_SITE_NAMES, preserve_order=True)


def _palm():
    return SceneEntityCfg("robot", body_names=(TRACKING_PALM_BODY_NAME,), preserve_order=True)


def _camera():
    return ObservationTermCfg(
        func=PoseTrackerObs,
        params={
            "command_name": "motion",
            "robot_cfg": _palm(),
            "object_cfg": SceneEntityCfg("object"),
            "bias_pos_range_m": (-0.008, 0.008),
            "bias_rot_range_rad": (-0.05, 0.05),
            "jitter_pos_range_m": (-0.002, 0.002),
            "jitter_rot_range_rad": (-0.015, 0.015),
            "delay_ticks": (1, 1),
            "dropout_prob": 0.05,
            "rollout_dropout_prob": 0.03,
            "dropout_continue_prob": 0.78,
            "max_dropout_ticks": 40,
        },
    )


def _measurements(scale, *, noisy):
    def noise(width):
        return UniformNoiseCfg(n_min=-width, n_max=width) if noisy else None

    position = {"asset_cfg": finger_joint_cfg()}
    if noisy:
        position["biased"] = True
    return {
        "motion": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "motion"}),
        "joint_pos": ObservationTermCfg(
            func=observations.joint_pos_rel,
            params=position,
            noise=noise(JOINT_POS_NOISE),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": finger_joint_cfg()},
            scale=scale,
            noise=noise(JOINT_VEL_NOISE),
        ),
    }


def _last_action():
    return ObservationTermCfg(func=mdp.last_action, params={"action_name": "joint_pos"})


def observation_groups(*, joint_vel_scale=0.25):
    # Insertion order fixes the column offsets of both checkpoint inputs.
    actor = _measurements(joint_vel_scale, noisy=True)
    actor.update(object_pose=_camera(), last_action=_last_action())
    critic = _measurements(joint_vel_scale, noisy=False)
    critic.update(
        object_pose=ObservationTermCfg(
            func=observations.pen_pose_features_in_palm,
            params={"command_name": "motion", "robot_cfg": _palm()},
        ),
        last_action=_last_action(),
        link_pos=ObservationTermCfg(
            func=observations.link_pts_in_palm,
            params={"link_cfg": link_site_cfg(), "robot_cfg": _palm()},
        ),
        joint_pos_err=ObservationTermCfg(
            func=observations.joint_pos_err, params={"joint_cfg": finger_joint_cfg()}
        ),
        link_pos_err=ObservationTermCfg(
            func=observations.link_pos_err,
            params={"link_cfg": link_site_cfg(), "robot_cfg": _palm()},
        ),
    )
    return {
        "policy": observation_group(actor, enable_corruption=True),
        "critic": observation_group(critic, enable_corruption=False),
    }
