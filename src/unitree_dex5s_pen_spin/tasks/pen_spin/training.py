"""Build the Dex5s environment with the contact and reset curricula."""

import hashlib
import math
from pathlib import Path


def verify_hand_assets(config):
    """Pin both the geometry and the fitted parameters used for training."""
    from unitree_dex5s_pen_spin.hand.profiles import PRODUCTION_DEX5S as hand

    for path, digest in (
        (hand.usd_path, hand.usd_sha256),
        (hand.parameters_path, config["dex5s_parameters_sha256"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Dex5s asset checksum for {path.name}")
    if config["control_hz"] != 50:
        raise ValueError("The 200 Hz simulation requires 50 Hz policy control")


def apply_dex5s_contact_overrides(env_cfg, config):
    for material in ("silicone", "metal"):
        key = f"{material}_sliding_friction"
        env_cfg.events["dex5s_contact"].params[key] = tuple(config[f"dex5s_{key}"])


def configure_tracking(env_cfg, config):
    """Apply the observation, reward and randomization settings shared with evaluation."""
    from isaaclab.managers import RewardTermCfg

    from unitree_dex5s_pen_spin.assets.pen import PEN_MASS_KG
    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp.rewards import (
        ReferenceContactAxialReward,
        ReferenceContactReward,
        ReferenceContactSurfaceReward,
    )

    env_cfg.pen_context_layout = config["pen_context_layout"]
    env_cfg.dex5s_wm_contact_context = config["dex5s_wm_contact_context"]
    motion = env_cfg.commands["motion"]
    motion.reset_mode = config["tracking_reset_mode"]
    motion.derive_reference_contacts = True
    env_cfg.actions["joint_pos"].alpha = config["action_alpha"]
    for key in ("action_rate", "action_accel", "finger_collision"):
        env_cfg.rewards[key].weight = config[f"{key}_weight"]
    for key, func, params in (
        ("reference_contact", ReferenceContactReward, ()),
        ("reference_contact_axial", ReferenceContactAxialReward, ("tolerance", "sigma", "min_confidence")),
        (
            "reference_contact_surface",
            ReferenceContactSurfaceReward,
            ("tolerance", "sigma", "normal_sigma", "min_confidence"),
        ),
    ):
        env_cfg.rewards[key] = RewardTermCfg(
            func=func,
            weight=config[f"{key}_weight"],
            params={k: config[f"{key}_{k}"] for k in params},
        )
    # Sample mass before geometry and contact randomization, as in the reference run.
    mass = env_cfg.events.pop("pen_mass_dr")
    env_cfg.events = type(env_cfg.events)({"pen_mass_dr": mass, **env_cfg.events})
    mass.params["mass_distribution_params"] = tuple(
        grams / (1000 * PEN_MASS_KG) for grams in config["pen_mass_range_g"]
    )
    env_cfg.events["pen_dimensions"].params["diameter_range_m"] = tuple(
        mm / 1000 for mm in config["pen_diameter_range_mm"]
    )
    apply_dex5s_contact_overrides(env_cfg, config)


def configure_training_curricula(env_cfg, cfg):
    """Set the training-only contact distribution and start schedules."""
    from isaaclab.managers import CurriculumTermCfg

    from unitree_dex5s_pen_spin.tasks.pen_spin.mdp import curriculum

    env_cfg.events["dex5s_contact"].params.update(
        low_torsion_fraction=cfg.dex5s_low_torsion_fraction,
        low_torsion_range=cfg.dex5s_low_torsion_range_m,
    )
    library = Path(cfg.dex5s_start_library).resolve()
    if hashlib.sha256(library.read_bytes()).hexdigest() != cfg.dex5s_start_library_sha256:
        raise ValueError("Dex5s start library differs from its recorded hash")

    for name, (warmup, rampup) in (
        ("dex5s_start_curriculum", cfg.dex5s_start_curriculum_range),
        ("dex5s_off_axis_reset_curriculum", cfg.dex5s_off_axis_reset_curriculum_range),
    ):
        env_cfg.curriculum[name] = CurriculumTermCfg(
            func=curriculum.linear_schedule,
            params={"warmup_frac": warmup, "rampup_frac": rampup},
        )
    x, y, z, twist_deg, swing_y_deg, swing_z_deg = cfg.dex5s_trajectory_reset_limits
    twist = math.radians(twist_deg)
    env_cfg.events["reset_pen_state"].params.update(
        dex5s_start_library=str(library),
        dex5s_measured_start_fraction=cfg.dex5s_measured_start_fraction,
        dex5s_synthetic_start_limits=cfg.dex5s_synthetic_start_limits,
        dex5s_start_curriculum_term="dex5s_start_curriculum",
        dex5s_start_measured_initial_fraction=cfg.dex5s_start_measured_initial_fraction,
        pen_slide_range=(-x, x),
        pen_twist_range=(-twist, twist),
        off_axis_limits=(y, z, math.radians(swing_y_deg), math.radians(swing_z_deg)),
        off_axis_curriculum_term="dex5s_off_axis_reset_curriculum",
    )
