"""Build the task before adding hand-specific physics and training overrides."""

from math import radians

from isaaclab.envs import mdp
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)

from unitree_dex5s_pen_spin.assets.pen import PEN_MASS_KG, build_cylinder_pen_cfg
from unitree_dex5s_pen_spin.backend.randomization import encoder_bias
from unitree_dex5s_pen_spin.backend.source import (
    TaskCameraCfg,
    TaskCfg,
    TaskSceneCfg,
    TaskSimCfg,
)
from unitree_dex5s_pen_spin.backend.terms import MetricsTermCfg, SceneEntityCfg

from ..mdp import (
    curriculum,
    events,
    metrics,
    pulses,
    rewards,
    terminations,
)
from ..mdp.actions import ResidualFilteredActionCfg
from ..mdp.commands import PenSpinReferenceCommandCfg
from .constants import (
    TRACKING_CLIP_WRIST_TO_PALM_QUAT,
    TRACKING_FINGERTIP_BODY_NAMES,
    TRACKING_JOINT_NAMES,
    TRACKING_LINK_SITE_NAMES,
    TRACKING_MUJOCO_IMPRATIO,
    TRACKING_NCONMAX,
    TRACKING_NJMAX,
    TRACKING_PALM_BODY_NAME,
    TRACKING_SELF_COLLISION_GROUPS,
)
from .policy import finger_joint_cfg, link_site_cfg, observation_groups

_SCHEDULE = "disturbance_curriculum"
_DRIVES = "right_.*_joint"


def _palm():
    return SceneEntityCfg("robot", body_names=(TRACKING_PALM_BODY_NAME,))


def _motors():
    return SceneEntityCfg("robot", actuator_names=(_DRIVES,), preserve_order=True)


def _tracking():
    return {"robot_cfg": _palm(), "object_cfg": SceneEntityCfg("object")}


def _wrenches():
    tips = TRACKING_FINGERTIP_BODY_NAMES

    def scales(thumb, other):
        return {tip: thumb if i == 0 else other for i, tip in enumerate(tips)}

    def step(func, asset, **params):
        return EventTermCfg(
            func=func,
            mode="step",
            params=dict(asset_cfg=asset, **params, curriculum_term=_SCHEDULE),
        )

    shaft = SceneEntityCfg("object", body_names=("pen",))
    fingers = SceneEntityCfg("robot", body_names=tips)
    return (
        step(
            pulses.PenWrench,
            shaft,
            grav_mult_range=(1.0, 2.0),
            angular_accel=375.0,
            active_s_range=(0.2, 0.4),
            silence_s_range=(0.5, 1.2),
            decay_to_frac=0.02,
            warmup_time_s=1.0,
        ),
        step(
            pulses.FingertipForce,
            fingers,
            grav_mult_range=(0.0, 4.0),
            force_scale=scales(0.82, 0.4),
            offset_radius_scale=dict.fromkeys(tips, 0.9),
            duration_s=(0.1, 0.3),
            cooldown_s=(0.5, 1.5),
        ),
    )


def _events():
    def startup(func, **params):
        return EventTermCfg(func=func, mode="startup", params=params)

    pen, fingers = _wrenches()
    return {
        "pen_mass_dr": startup(
            mdp.randomize_rigid_body_mass,
            asset_cfg=SceneEntityCfg("object", body_names=("pen",)),
            mass_distribution_params=(0.020 / PEN_MASS_KG, 0.075 / PEN_MASS_KG),
            operation="scale",
            distribution="uniform",
            recompute_inertia=True,
            min_mass=1e-6,
        ),
        "reset_pen_state": EventTermCfg(
            func=events.reset_from_clip,
            mode="reset",
            params={
                "command_name": "motion",
                "pen_slide_range": (-0.02, 0.02),
                "pen_twist_range": (-radians(20), radians(20)),
                "curriculum_term": _SCHEDULE,
            },
        ),
        "pen_com_dr": startup(
            mdp.randomize_rigid_body_com,
            asset_cfg=SceneEntityCfg("object", body_names=("pen",)),
            com_range={
                "x": (-0.035, 0.035),
                "y": (-0.0004, 0.0004),
                "z": (-0.0004, 0.0004),
            },
        ),
        "joint_offset_dr": startup(
            encoder_bias,
            asset_cfg=SceneEntityCfg("robot", joint_names=".*"),
            bias_range=(-0.008, 0.008),
        ),
        "pen_wrench_dr": pen,
        "pen_dimensions": startup(
            events.sample_cylinder_geometry,
            diameter_range_m=(0.0145, 0.0185),
            total_length_range_m=(0.195, 0.255),
            asset_cfg=SceneEntityCfg(
                "object",
                body_names=("pen",),
                geom_names=("shaft",),
                preserve_order=True,
            ),
        ),
        "fingertip_random_force": fingers,
    }


def _reward(func, weight, **params):
    return RewardTermCfg(func=func, weight=weight, params=params)


def _energy():
    return {
        "torque": _reward(rewards.torque_l2_penalty, -0.8, asset_cfg=_motors()),
        "torque_excess": _reward(rewards.torque_limit_excess, -2.0, asset_cfg=_motors(), threshold=0.85),
        "mech_power": _reward(rewards.mechanical_power_penalty, -0.2, asset_cfg=_motors()),
    }


def _rewards():
    return dict(
        object_pos=_reward(rewards.pen_position_reward, 2.5, **_tracking(), sigma=0.045),
        object_rot=_reward(
            rewards.pen_axis_point_tracking_reward,
            8.0,
            **_tracking(),
            axis_point_radius_m=0.1,
            sigma=0.04,
        ),
        link_pos=_reward(
            rewards.link_tracking_reward,
            1.2,
            link_cfg=link_site_cfg(),
            robot_cfg=_palm(),
            sigma=0.03,
        ),
        joint_pos=_reward(rewards.joint_tracking_reward, 0.8, joint_cfg=finger_joint_cfg(), sigma=0.12),
        action_rate=_reward(rewards.action_rate_penalty, -0.5),
        action_accel=_reward(rewards.action_accel_penalty, -0.5),
        **_energy(),
        finger_collision=_reward(
            rewards.self_collision_penalty,
            -0.5,
            link_geom_groups=TRACKING_SELF_COLLISION_GROUPS,
        ),
    )


def _metrics():
    def measure(func, **params):
        return MetricsTermCfg(func=func, params=params)

    return {
        "pen_pos_err_cm": measure(metrics.pen_pos_err_cm, robot_cfg=_palm()),
        "pen_tilt_err_deg": measure(metrics.pen_tilt_err_deg, robot_cfg=_palm()),
        "action_rate_sq": measure(mdp.action_rate_l2),
        "action_accel_sq": measure(metrics.action_accel_l2),
        "finger_speed_rms": measure(metrics.finger_speed_rms, joint_cfg=finger_joint_cfg()),
        "finger_accel_rms": measure(metrics.finger_accel_rms, joint_cfg=finger_joint_cfg()),
        "torque_sat_ratio": measure(metrics.torque_sat_ratio, asset_cfg=_motors()),
    }


def _terminations():
    return {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "unstable": TerminationTermCfg(
            func=terminations.invalid_sim_state,
            params={"object_cfg": SceneEntityCfg("object")},
        ),
        "pen_pos_limit": TerminationTermCfg(
            func=terminations.pen_pos_out_of_bounds,
            params=dict(**_tracking(), threshold=0.055),
        ),
        "pen_tilt_limit": TerminationTermCfg(
            func=terminations.pen_tilt_out_of_bounds,
            params=dict(**_tracking(), threshold_deg=65.0),
        ),
        "clip_completed": TerminationTermCfg(func=terminations.clip_completed, time_out=True),
    }


def validate_recipe(config):
    """Reject incompatible training settings and checkpoint observation layouts."""
    for key, expected in {
        "solver_iterations": None,
        "solver_ls_iterations": None,
        "contact_sensor": "geometric",
        "hand_pen_contact": True,
        "actor_layer_norm": False,
        "failure_head": False,
        "camera_dropout": "burst",
        "joint_vel_scale": 0.25,
        "action_disturbance": "freeze",
        "external_disturbance": "pulse",
        "adaptive_sampling": "bin",
        "energy_reward": "power",
    }.items():
        if key not in config or config[key] != expected:
            raise ValueError(f"Expected {key}={expected!r} for orig5 power")


def dex5s_pen_spin_env_cfg(config=None) -> TaskCfg:
    if config is not None:
        validate_recipe(config)
    command = PenSpinReferenceCommandCfg(
        joint_names=TRACKING_JOINT_NAMES,
        link_names=TRACKING_LINK_SITE_NAMES,
        clip_wrist_to_palm_quat=TRACKING_CLIP_WRIST_TO_PALM_QUAT,
    )
    action = ResidualFilteredActionCfg(joint_names=[_DRIVES])
    ramp = CurriculumTermCfg(
        func=curriculum.linear_schedule,
        params={"warmup_frac": 0.125, "rampup_frac": 0.75},
    )
    return TaskCfg(
        scene=TaskSceneCfg(assets={"object": build_cylinder_pen_cfg()}, num_envs=8192, env_spacing=0.0),
        observations=observation_groups(),
        actions={"joint_pos": action},
        commands={"motion": command},
        events=_events(),
        rewards=_rewards(),
        terminations=_terminations(),
        curriculum={_SCHEDULE: ramp},
        metrics=_metrics(),
        camera=TaskCameraCfg(distance=0.45, elevation=-25.0, azimuth=-40.0),
        sim=TaskSimCfg(
            timestep=0.005,
            impratio=TRACKING_MUJOCO_IMPRATIO,
            nconmax=TRACKING_NCONMAX,
            njmax=TRACKING_NJMAX,
        ),
        decimation=4,
        episode_length_s=45.0,
    )
