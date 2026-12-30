<div align="center">
  <h1 align="center">Unitree Dex5s Pen Spin</h1>
  <a href="https://www.unitree.com/" target="_blank">
    <img src="https://www.unitree.com/images/0079f8938336436e955ea3a98c4e1e59.svg" alt="Unitree LOGO" width="15%">
  </a>
  <p align="center"><b>SuperMimic world-model RL for dexterous pen spinning on the Unitree Dex5s hand</b></p>
  <p align="center">
    <a href="#highlights">Highlights</a> ·
    <a href="#open-source-roadmap">Roadmap</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#training">Training</a> ·
    <a href="#results">Results</a> ·
    <a href="#layout">Layout</a> ·
    <a href="#deployment">Deployment</a>
  </p>
  <p align="center">
    <a href="#highlights"><img src="https://img.shields.io/badge/Hand-Unitree%20Dex5s%20(22--DoF)-black" alt="Unitree Dex5s"></a>
    <a href="#highlights"><img src="https://img.shields.io/badge/Physics-Isaac%20Lab%203%20%7C%20Newton%20%7C%20MuJoCo%20Warp-6A5ACD" alt="Simulation Stack"></a>
    <a href="#results"><img src="https://img.shields.io/badge/Benchmark-93.4%25%20Nominal%20%7C%2086.3%25%20Disturbed-2E8B57" alt="Benchmark Results"></a>
    <a href="checkpoints/ref_model.pt"><img src="https://img.shields.io/badge/Checkpoint-Included-B31B1B" alt="Pretrained Checkpoint"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD--3--Clause-blue" alt="BSD-3-Clause"></a>
  </p>
</div>

<table align="center">
  <tr>
    <th>Simulation</th>
    <th>Real World</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/sim.webp" width="320" alt="Side view of the simulated Dex5s spinning a pen in Viser, clip 008"></td>
    <td align="center"><img src="docs/side.webp" width="320" alt="Side view of the physical Dex5s spinning a pen"></td>
  </tr>
</table>

**Unitree Dex5s Pen Spin** uses reinforcement learning to teach the Unitree Dex5s hand to spin a pen by mimicking human motion. Built on the SuperMimic pipeline, a differentiable world model learns from GPU-accelerated Isaac Lab and Newton rollouts to predict both motion and hand–pen contacts for policy optimization.

<a id="highlights"></a>

## 1. Highlights

1. **Dexterous pen spinning**: 22-joint Dex5s trained with SuperMimic across 10 motions, reaching **93.4%** success (nominal) and **86.3%** (disturbed) in simulation.
2. **High-dynamic tracking**: the policy reaches peak joint speeds of 7.02 rad/s (402°/s), showcasing the Dex5s hand's high-dynamic performance to support rapid hand–pen contact switches.
3. **System-identified Dex5s model** with calibrated per-joint dynamics (Stribeck friction, limits) and contact friction for tighter sim-to-real alignment.
4. **Contact prediction and curriculum**: world-model hand–pen contact prediction paired with reset curricula, contact rewards, and pen/disturbance randomization.
5. **Marker-free RGB-D perception**: the real-world setup uses a RealSense D435i with SAM 3 + SAM 2.1 and FoundationPose—simple, fast, and easy to obtain.

### Open-Source Roadmap

- [x] Simulation training &amp; evaluation code
- [x] Real-robot deployment code

<a id="quick-start"></a>

## 2. Quick Start

<a id="installation"></a>

### Installation

The simulation uses Isaac Lab 3.0 with the Newton physics engine. You need Linux, Git, Python 3.12, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU with a driver compatible with CUDA 13.0.

Run the following commands in Bash from the repository root. They install the pinned Isaac Lab revision in a sibling directory and create a Python environment.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab checkout e4df255fc38a2d1faf995774cfc4efbdf3b7936e
(cd ../IsaacLab && uv sync --python 3.12 --frozen --extra importers)
source ../IsaacLab/.venv/bin/activate
uv pip install -r requirements.txt
```

In a new shell, run `source ../IsaacLab/.venv/bin/activate` from the repository root before using the commands below.

<details>
<summary>Baseline environment versions</summary>

- **PyTorch**: `2.11.0` (CUDA `13.0`)
- **Warp**: `1.17.0`
- **MuJoCo &amp; MuJoCo Warp**: `3.15.0`
- **Newton**: [71eeba1](https://github.com/newton-physics/newton/tree/71eeba16a717d4dcf0b9dd7056a7b6f863054dc3)
- *Note: Isaac Lab may download its default ground plane on first use.*

</details>

### Visualize with Viser

Run the [pretrained checkpoint](checkpoints/ref_model.pt) in Newton and inspect the rollout in your browser:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python play.py --checkpoint checkpoints/ref_model.pt --reference
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). The solid pen shows the policy running in Newton and the translucent green pen shows the target reference motion. Use **Motion** to select a clip, **Reference pen** to toggle the overlay, and **Pause**, **Restart**, or **Speed** to control playback.

- Start on a specific clip with `--clip clip_004`.
- Load custom weights with `--checkpoint PATH`.
- Press `Ctrl+C` to stop.

To inspect the kinematic reference clips in `data/pen_spin`, use [view_kinematics.py](view_kinematics.py):

```bash
python view_kinematics.py --data data/pen_spin --raw
```


> [!TIP]
> Running on a remote GPU server? Forward port `8080` from your local machine:
> ```bash
> ssh -N -L 8080:127.0.0.1:8080 user@server
> ```

<a id="deployment"></a>

### Real-Robot Deployment

For RealSense pen tracking, bench checks, and 50 Hz deployment on the physical Dex5s hand, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

The vision stack combines FoundationPose 6D pose tracking with SAM 2.1 mask propagation and optional SAM 3 auto-seeding (click seeding `--seed click` is the default; pass `--seed sam3 --model small` on 24 GB GPUs for click-free detection and automatic re-acquisition; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for checkpoint mirrors and setup).

To optionally mirror the physical hand and tracked pen in a browser using the repository's `dex5s_right_hand.usd` (CPU-only; requires `viser`, `usd-core`, `scipy`, and `pyzmq`):

```bash
python view_kinematics.py --live --pose-endpoint tcp://127.0.0.1:5565 \
  --frame-endpoint tcp://127.0.0.1:5566
```

The mirror follows the active clip and measured 22-joint `q` broadcast by `deploy.py --frame-endpoint tcp://127.0.0.1:5566`, and provides browser toggles for the ghost reference hand and pen. Add `--dds-interface lo` (requires `unitree_sdk2py`) to subscribe passively to the hand's DDS state when `deploy.py` is not running.

<a id="evaluate-success-rates"></a>

### Evaluate Success Rates

Use [evaluate.py](evaluate.py) to evaluate the pretrained policy on all 10 training clips. Both conditions include randomized physics and observation noise. The second command adds forces on the pen and fingertips, temporary joint freezes, and initial pose perturbations.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python evaluate.py --checkpoint checkpoints/ref_model.pt --disturbance 0
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python evaluate.py --checkpoint checkpoints/ref_model.pt --disturbance 1
```

Each command runs 128 trials per clip with seed 42. The first writes `logs/evaluation/disturbance_0.json` and the second writes `logs/evaluation/disturbance_1.json`. Use `--out PATH` to save a separate report or replace `checkpoints/ref_model.pt` with your own checkpoint.

<a id="training"></a>

## 3. Training

### Smoke Test

Verify data loading, simulation, world-model fitting, policy/critic updates, and checkpoint saving with 64 environments and 2 iterations (compilation disabled):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python train.py --smoke
```

The smoke run saves its own checkpoint in `logs/smoke_<timestamp>/model_final.pt`. The bundled policy in `checkpoints/` stays unchanged.

### Full Training

The full run uses 8,192 environments on one GPU (~48 GB VRAM; lower `num_envs` in [config.json](config.json) on smaller GPUs) for 20,000 iterations. The command below selects local TensorBoard logging. Omitting `--logger tensorboard` uses Weights & Biases as configured in [config.json](config.json).

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python train.py --logger tensorboard
```

Checkpoints are saved every 2,000 iterations, and the final weights are written to `logs/<run_name>/model_final.pt`. Monitor training metrics with TensorBoard:

```bash
tensorboard --logdir logs
```

### Training metrics

TensorBoard and W&B use the same metric names. Each step on the horizontal axis represents one training iteration.

| Group | What it measures |
| --- | --- |
| `episode` | Return, length in control steps, and clip completion rate. `step_reward` is the mean reward per step during the current collection. |
| `tracking` | Pen position error (cm), tilt error (degrees), and torque saturation. |
| `termination` | Fraction of episodes that triggered each termination condition. Conditions can overlap. |
| `reward` | Weighted contributions to the episode return, including contact, smoothness, and energy. |
| `wm` and `holdout` | World-model losses on training and held-out environments. |
| `policy` | Actor and critic losses, actor gradient norm, imagined reward, and imagined survival. |
| `curriculum` and `training` | Curriculum progress, learning rate, and total simulation steps across environments. |

Episode statistics, tracking errors, termination rates, and reward contributions use the latest 1,000 completed episodes by default. Training episodes can start partway through a clip, so `episode/completion_rate` differs from the full-clip benchmark success rate.

<a id="results"></a>

## 4. Benchmark Results

<a id="reference-checkpoint"></a>

We evaluated the [pretrained checkpoint](checkpoints/ref_model.pt) in simulation across all 10 training clips (128 randomized environments per clip, 1,280 trials per condition, seed 42). Results can vary slightly between GPU runs.

<table>
  <tr>
    <th>Condition</th>
    <th align="right">Successful Trials</th>
    <th align="right">Success Rate</th>
    <th align="right">Mean Survival</th>
    <th align="right">Clips ≥ 50%</th>
  </tr>
  <tr>
    <td>No extra disturbances (<code>--disturbance 0</code>)</td>
    <td align="right">1,195 / 1,280</td>
    <td align="right"><b>93.4%</b></td>
    <td align="right">95.0%</td>
    <td align="right">10 / 10</td>
  </tr>
  <tr>
    <td>Training disturbances (<code>--disturbance 1</code>)</td>
    <td align="right">1,105 / 1,280</td>
    <td align="right"><b>86.3%</b></td>
    <td align="right">90.7%</td>
    <td align="right">10 / 10</td>
  </tr>
</table>

See [RESULTS.md](docs/RESULTS.md) for the full evaluation protocol, termination criteria, and per-clip breakdown.

<a id="layout"></a>

## 5. Repository Layout

```text
unitree_dex5s_pen_spin/
├── README.md / LICENSE
├── docs/
│   ├── license/                  # third-party licenses and credits
│   ├── DEPLOYMENT.md             # real-robot bring-up, calibration, and 50 Hz deployment
│   ├── RESULTS.md                # evaluation protocol and per-clip results
│   └── *.webp                    # simulation and real-world demos
├── scripts/
│   ├── deploy.sh                 # real-robot deployment launcher
│   └── fp5d.sh                   # RealSense + SAM 3 + SAM 2.1 + FoundationPose launcher
├── config.json                   # baseline training and curriculum hyperparameters
├── requirements.txt              # Python dependencies
├── train.py                      # single-GPU training entry point (--smoke supported)
├── play.py                       # Newton rollout playback with interactive Viser viewer
├── view_kinematics.py            # CPU-only Viser viewer for kinematic reference clips
├── evaluate.py                   # multi-clip benchmark evaluation (--disturbance 0 / 1)
├── deploy.py                     # 50 Hz real-robot deployment CLI (check / probe / run / export-onnx)
├── checkpoints/
│   └── ref_model.pt              # pretrained baseline policy checkpoint
├── data/
│   ├── recipe.json               # clip set recipe
│   ├── starts.json               # 27 measured starting poses
│   └── pen_spin/                 # 10 reference clips (.npz) and index.json
├── tests/                        # unit tests for simulation, training, deployment, and FP5D
└── src/unitree_dex5s_pen_spin/
    ├── viewer.py                 # Viser scene and interactive playback controls
    ├── assets/                   # cylindrical pen, USD resources, dex5s_sysid_v2.json
    ├── backend/                  # Isaac Lab / Newton environment conversion, contacts, randomization
    ├── deploy/                   # 50 Hz real-robot DDS control loop, policy runner, and pose adapter
    ├── fp5d/                     # RealSense D435i stream, SAM segmentation, and 5D pose observer
    ├── hand/                     # Dex5s configuration, calibrated dynamics, limits and friction
    ├── rl/                       # SuperMimic world model, actor-critic, replay buffer, runner
    └── tasks/pen_spin/           # motion loading, task configuration, tracking and rewards
```

<a id="acknowledgements"></a>

## 6. Acknowledgements

- [SuperMimic](https://github.com/HybridRobotics/supermimic) and [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) for reference implementations of world-model and policy training.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton), and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) for GPU-accelerated simulation.
- [SAM 2](https://github.com/facebookresearch/sam2), [SAM 3](https://github.com/facebookresearch/sam3), and [FoundationPose](https://github.com/NVlabs/FoundationPose) for pen detection, segmentation, and pose tracking on the physical robot.

<a id="licensing"></a>

## 7. License

This project is released under the [BSD-3-Clause](LICENSE). Third-party components retain their original licenses. See [docs/license](docs/license).
