"""Train the Unitree Dex5s pen-spin policy on a single GPU."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent


class TrainingConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run two small iterations without compilation.")
    parser.add_argument("--logger", choices=("tensorboard", "wandb"), default=None, help="Override logger.")
    parser.add_argument("--wandb-project", default=None, help="Weights & Biases project name.")
    parser.add_argument("--device", default=None, help="Override CUDA device string (e.g. cuda:0).")
    args = parser.parse_args()
    import numpy as np
    import torch
    import warp as wp
    from isaaclab.app import launch_simulation

    from unitree_dex5s_pen_spin.rl.runner import PenSpinRunner
    from unitree_dex5s_pen_spin.tasks.pen_spin.config.environment import (
        dex5s_pen_spin_env_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.dataset import load_dataset
    from unitree_dex5s_pen_spin.tasks.pen_spin.dex5s_tracking import (
        build_dex5s_tracking_cfg,
    )
    from unitree_dex5s_pen_spin.tasks.pen_spin.training import (
        configure_tracking,
        configure_training_curricula,
        verify_hand_assets,
    )

    settings = json.loads((ROOT / "config.json").read_text())
    cfg = TrainingConfig(**settings)
    if args.logger is not None:
        cfg.logger = args.logger
    if args.wandb_project is not None:
        cfg.wandb_project = args.wandb_project
    if args.device is not None:
        cfg.device = args.device
    if args.smoke:
        cfg.num_envs = cfg.wm_batch = cfg.pi_batch = 64
        cfg.max_iterations = 2
        cfg.wm_only_iters = cfg.wm_batches = 1
        cfg.compile = cfg.compile_policy = False
        cfg.run_prefix = "smoke"
        cfg.logger = "tensorboard"
    for key in ("recipe_path", "clips_root", "dex5s_start_library"):
        setattr(cfg, key, str(ROOT / getattr(cfg, key)))
    verify_hand_assets(settings)
    dataset = load_dataset(cfg.recipe_path, root=cfg.clips_root, verify=True)
    starts = json.loads(Path(cfg.dex5s_start_library).read_text())["train"]
    if {s["clip"] for s in starts} != {c.clip_id for c in dataset.clips}:
        raise ValueError("Measured starts and reference clips differ")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA.")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    wp.set_device(cfg.device)
    task = dex5s_pen_spin_env_cfg(settings)
    task.scene.num_envs = cfg.num_envs
    task.commands["motion"].recipe_path = cfg.recipe_path
    task.commands["motion"].clips_root = cfg.clips_root
    env_cfg = build_dex5s_tracking_cfg(
        task,
        dex5s_domain_randomization=cfg.dex5s_domain_randomization,
        contact_sensor=cfg.contact_sensor,
    )
    env_cfg.seed = cfg.seed
    configure_tracking(env_cfg, settings)
    configure_training_curricula(env_cfg, cfg)
    folder = ROOT / cfg.log_dir / f"{cfg.run_prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    with launch_simulation(env_cfg):
        env = env_cfg.class_type(env_cfg, device=cfg.device)
        runner = None
        try:
            runner = PenSpinRunner(env, cfg, folder)
            runner.learn()
        except KeyboardInterrupt:
            if runner is not None:
                runner.save(folder / "model_interrupted.pt")
            raise
        finally:
            if runner is not None:
                runner.close()
            env.close()


if __name__ == "__main__":
    main()
