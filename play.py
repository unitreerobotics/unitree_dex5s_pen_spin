"""Run the Dex5s actor in Newton and display the rollout in Viser."""

import argparse
import math
from contextlib import closing, nullcontext
from pathlib import Path

from unitree_dex5s_pen_spin.rl.policy import ROOT, load_policy


def playback_config(cfg):
    from unitree_dex5s_pen_spin.assets.pen import PEN_DIAMETER_M, PEN_LENGTH_M
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.environment import (
        dex5s_pen_spin_env_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_tracking import (
        build_dex5s_tracking_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.training import (
        apply_dex5s_contact_overrides,
        verify_hand_assets,
    )

    verify_hand_assets(cfg)
    task = dex5s_pen_spin_env_cfg(cfg)
    task.scene.num_envs = 1
    motion = task.commands["motion"]
    motion.recipe_path = str(ROOT / "data/recipe.json")
    motion.clips_root = str(ROOT / "data")
    motion.init_hold_prob = 1.0
    motion.init_hold_s = (1.0, 1.0)
    # Nominal hardware playback retains sensor noise but disables training disturbances.
    task.events = {k: task.events[k] for k in ("reset_pen_state", "pen_dimensions")}
    task.events["reset_pen_state"].params = {"command_name": "motion"}
    task.events["pen_dimensions"].params.update(
        diameter_range_m=(PEN_DIAMETER_M,) * 2, total_length_range_m=(PEN_LENGTH_M,) * 2
    )
    task.curriculum = {}
    task.actions["joint_pos"].alpha = cfg["action_alpha"]
    task.actions["joint_pos"].mask_prob = 0.0
    task.observations["policy"].object_pose.params["delay_ticks"] = (0, 0)
    for name in ("pen_pos_limit", "pen_tilt_limit"):
        task.terminations.pop(name)
    result = build_dex5s_tracking_cfg(
        task,
        playback=True,
    )
    result.seed = cfg["seed"]
    result.dex5s_wm_contact_context = False
    apply_dex5s_contact_overrides(result, cfg)
    return result


def main():
    from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset

    dataset = load_dataset(ROOT / "data/recipe.json", verify=False)
    clips = [clip.path.stem for clip in dataset.clips]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip", choices=clips, default=clips[0])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--reference", action="store_true", help="Overlay the target pen in green.")
    parser.add_argument(
        "--pose-endpoint", help="Subscribe to FP5D for the actor's palm-local pen observation."
    )
    parser.add_argument(
        "--pose-max-age",
        type=float,
        default=0.50,
        help="Maximum FP5D acquisition age in seconds (default: 0.50).",
    )
    parser.add_argument(
        "--steps", type=int, default=0, help="Stop after N simulation steps. Default loops forever."
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Missing {args.checkpoint}. Supply --checkpoint /path/to/model_final.pt")
    if args.steps < 0 or not 1 <= args.port <= 65535:
        parser.error("Use a nonnegative step count and a port from 1 to 65535.")
    if not math.isfinite(args.pose_max_age) or args.pose_max_age <= 0:
        parser.error("--pose-max-age must be finite and positive")

    import warp as wp
    from isaaclab.app import launch_simulation

    device = "cuda:0"
    wp.set_device(device)
    actor, cfg = load_policy(args.checkpoint, device)
    env_cfg = playback_config(cfg)
    with launch_simulation(env_cfg):
        env = env_cfg.class_type(env_cfg, device=device)
        try:
            from unitree_dex5s_pen_spin.viewer import show_policy

            source = nullcontext()
            if args.pose_endpoint is not None:
                from unitree_dex5s_pen_spin.fp5d.poses import PoseReceiver

                source = closing(PoseReceiver(args.pose_endpoint, args.clip, args.pose_max_age))
            with source as receiver:
                show_policy(env, actor, args.clip, args.port, args.steps, args.reference, receiver)
        finally:
            env.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
