"""Evaluate the Dex5s pen-spin policy over every reference clip."""

import argparse
import json
from pathlib import Path

from unitree_dex5s_pen_spin.rl.policy import ROOT, load_policy


def constant_disturbance(env, env_ids, value):
    return {"value": value}


def evaluation_config(config, args):
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.environment import (
        dex5s_pen_spin_env_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_tracking import (
        build_dex5s_tracking_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.training import (
        configure_tracking,
        verify_hand_assets,
    )

    verify_hand_assets(config)
    # Keep training physics, observations and terminations. Start directly from
    # each demonstration without the training-only start library or curricula.
    task = dex5s_pen_spin_env_cfg(config)
    task.scene.num_envs = args.num_envs
    motion = task.commands["motion"]
    motion.recipe_path = str(ROOT / "data/recipe.json")
    motion.clips_root = str(ROOT / "data")
    motion.init_hold_prob = 1.0
    motion.init_hold_s = (1.0, 1.0)
    cfg = build_dex5s_tracking_cfg(
        task,
        dex5s_domain_randomization=True,
        contact_sensor=config["contact_sensor"],
    )
    cfg.seed = args.seed
    configure_tracking(cfg, config)
    term = cfg.curriculum["disturbance_curriculum"]
    term.func = constant_disturbance
    term.params = {"value": float(args.disturbance)}
    return cfg


def evaluate_clips(env, actor):
    import torch

    motion = env.command_manager.get_term("motion")
    # The simulator resets finished rows inside step(). Capture their last frame first.
    frame = torch.empty_like(motion.time_steps)

    def capture_frame(ids):
        frame.copy_(motion.time_steps)

    env.pre_reset_callbacks.append(capture_frame)
    try:
        return _evaluate_clips(env, actor, motion, frame)
    finally:
        env.pre_reset_callbacks.remove(capture_frame)


def _evaluate_clips(env, actor, motion, frame):
    import torch

    terms = env.termination_manager
    results = []
    for index, clip in enumerate(motion.clip_ids):
        motion.playback_clip = index
        obs, _ = env.reset()
        length = int(motion.trajectory_lengths[0])
        done = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        unstable = torch.zeros_like(done)
        success = torch.zeros_like(done)
        survived = torch.full_like(frame, length)
        while not done.all():
            with torch.no_grad():
                obs, _, terminated, timeout, _ = env.step(actor(obs["policy"]))
            ended = (terminated | timeout) & ~done
            if ended.any():
                unstable |= ended & terms.get_term("unstable")
                success |= ended & terms.get_term("clip_completed") & ~terminated & ~unstable
                survived = torch.where(ended & ~success, frame, survived)
                done |= ended
        valid = ~unstable
        trials = int(valid.sum())
        if not trials:
            raise RuntimeError(f"No stable trials for {clip}")
        successes = int(success.sum())
        rate = successes / trials
        survival = float((survived.clamp_min(0).float() / length)[valid].mean())
        results.append(
            dict(
                clip=clip,
                length=length,
                trials=trials,
                successes=successes,
                success_rate=rate,
                survived_fraction=survival,
                unstable=int(unstable.sum()),
            )
        )
        print(
            f"{clip}  {successes}/{trials}  success {rate:.1%}  survival {survival:.1%}  unstable {env.num_envs - trials}",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--disturbance", type=int, choices=(0, 1), required=True)
    parser.add_argument("--num-envs", type=int, default=128, help="Parallel trials per clip.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="JSON output path.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Missing {args.checkpoint}. Supply --checkpoint /path/to/model_final.pt")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")

    import torch
    import warp as wp
    from isaaclab.app import launch_simulation

    torch.manual_seed(args.seed)
    device = "cuda:0"
    wp.set_device(device)
    actor, config = load_policy(args.checkpoint, device)
    cfg = evaluation_config(config, args)
    with launch_simulation(cfg):
        env = cfg.class_type(cfg, device=device)
        try:
            clips = evaluate_clips(env, actor)
        finally:
            env.close()

    summary = dict(
        successes=sum(c["successes"] for c in clips),
        trials=sum(c["trials"] for c in clips),
        unstable=sum(c["unstable"] for c in clips),
        mean_success_rate=sum(c["success_rate"] for c in clips) / len(clips),
        mean_survived_fraction=sum(c["survived_fraction"] for c in clips) / len(clips),
        clips_above_half=sum(c["success_rate"] >= 0.5 for c in clips),
    )
    output = args.out or ROOT / "logs/evaluation" / f"disturbance_{args.disturbance}.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    protocol = dict(num_envs=args.num_envs, seed=args.seed, disturbance=args.disturbance, hold_s=1.0)
    output.write_text(json.dumps(dict(config=protocol, summary=summary, clips=clips), indent=2) + "\n")
    print(
        f"Disturbance {args.disturbance}  {summary['successes']}/{summary['trials']}  "
        f"success {summary['mean_success_rate']:.1%}  survival {summary['mean_survived_fraction']:.1%}  "
        f"clips >= 50% {summary['clips_above_half']}/{len(clips)}  unstable {summary['unstable']}"
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
