# Real-Robot Deployment

This guide runs the 50 Hz pen-spin policy on the Unitree Dex5s right hand using the RealSense D435i pen pose stream.

## 1. Prerequisites

- **Dex5s hand & Unitree SDK**: A rigidly mounted Unitree Dex5s right hand and a reachable physical e-stop or power cut-off. Download and install the Unitree Dex5-S driver (`dex5_lonicera`) and Python SDK (`unitree_sdk2py`) following the official [Unitree Dex5-S SDK Guide](https://support.unitree.com/home/en/Dex5-S_Development_Guide/Dex5-S%20SDK).
- **DDS daemon**: Start `dex5_lonicera` for the right hand on interface `lo`, domain `0`, at `200 Hz` (avoids Python DDS GIL saturation):
  ```bash
  dex5_lonicera -D -C -H right -i lo -f 200
  ```
  Keep only one DDS client connected at a time. Pass `-k` only during initial zeroing calibration; omit it for routine startups. After power cycles or USB disconnects, check the `dex5_lonicera` startup log `encoder gap list`; if any joint's `OutPos vs pos` gap exceeds ~`0.03 rad`, re-run zeroing calibration with `-k` before deployment so un-folded multi-turn rotor drift does not shift finger zero points.
- **Deployment Python environment**: `Python >= 3.10`, `NumPy >= 2.0`, `PyTorch >= 2.6` (CPU is sufficient; 2.6+ provides `weights_only=True` / `safe_globals` checkpoint loading and ONNX export compatibility), `PyZMQ` (for the FP5D pose stream, `--frame-endpoint`, `fp5d.sh play`, and live visualization), and `unitree_sdk2py` (or pass `--sdk-path`), plus optional `onnx` (for `export-onnx` and `--engine onnx`) and `onnxruntime` (for `--engine onnx`). Note that `requirements.txt` is for the Isaac Lab environment only and does not include these deployment packages; if the Isaac Lab venv is active, export `DEPLOY_PYTHON` and `FP5D_PYTHON` (or deactivate it) before running `deploy.sh` or `fp5d.sh`.
- **Vision stack (`scripts/fp5d.sh`)**: A rigidly mounted RealSense D435i with SAM 3 (optional click-free auto-detection & re-acquisition) + SAM 2.1 (real-time mask propagation) + FoundationPose (6D pose tracking):
  1. **FoundationPose**: Clone [FoundationPose inference library](https://github.com/nvidia-isaac/foundation-pose-inference-library/tree/89dd4cfec75f944b9fca52d9cb282725f1666c12) and follow its README to build the C++/TensorRT shared library and Python bindings, and place the exported/downloaded `refiner_net.onnx` and `score_net.onnx` under `$FP_ROOT/weights/` (TensorRT engines are cached under `$FP_ROOT/engine_cache/pen`).
  2. **SAM 2.1**: Clone [SAM2 realtime](https://github.com/Gy920/segment-anything-2-real-time/tree/e3623cda3f748df999f76db663f08da7a884a820), install it per its README, and download `sam2.1_hiera_large.pt` (or `small` for `--model small`) via its `checkpoints/download_ckpts.sh` into `$SAM_ROOT/checkpoints/` (legacy `point-to-pose` checkouts with `third_party/sam2-realtime/` and `checkpoints/sam2.1/` are also supported).
  3. **SAM 3 (optional auto-seeding, `--pen cylinder` only)**: Seeding defaults to click mode (`--seed click`, `FP5D_SEED=click`); pass `--seed sam3` (`FP5D_SEED=sam3`) to enable click-free SAM 3 auto-seeding and automatic re-acquisition. Clone [facebookresearch/sam3](https://github.com/facebookresearch/sam3) into `../sam3` (or export `SAM3_ROOT`), install it per its README (or its runtime dependencies such as `timm`, `einops`, `ftfy`, `regex`, `iopath`, `huggingface_hub`, `pycocotools`, `psutil`, `tqdm`, `Pillow`), and download `sam3.pt`. `SAM3_CKPT` defaults to `~/.cache/sam3/sam3.pt`; place the checkpoint there or export `SAM3_CKPT=/path/to/sam3.pt`. Hugging Face [facebook/sam3](https://huggingface.co/facebook/sam3) is gated: accept the Meta SAM License and authenticate before downloading; [ModelScope facebook/sam3](https://www.modelscope.cn/models/facebook/sam3) is an alternative mirror. SAM 3 uses ~5.6 GB peak VRAM (~19 GB combined with FoundationPose TensorRT + `--model small` SAM 2.1 on a 24 GB GPU; pass `--model small` on 24 GB GPUs) and runs synchronously (~200 ms per 3-prompt detection pass) only during initial seeding or sustained-loss re-acquisition.
  4. **Python & environment variables**: Use a CUDA PyTorch environment with NumPy, SciPy, OpenCV ≥ 4.10, `pyrealsense2`, `pyzmq`, and FoundationPose Python bindings, then export:
     ```bash
     export FP5D_PYTHON=/path/to/vision-venv/bin/python
     export FP_ROOT=/path/to/foundation-pose-inference-library
     export SAM_ROOT=/path/to/segment-anything-2-real-time
     # Optional SAM 3 auto-seeding (default seeding is click; enable with --seed sam3)
     # export SAM3_ROOT=/path/to/sam3
     # export SAM3_CKPT=~/.cache/sam3/sam3.pt
     # Optional: if libfoundation_pose_nvidia.so is outside $FP_ROOT/build or $FP_ROOT/build-gcc13
     # export FP_LIBRARY=/path/to/libfoundation_pose_nvidia.so
     ```
  5. **Pen mesh**: `--pen cylinder` uses built-in 18 mm (`black-ring`) or 16 mm (`pink-ends`) cylinder meshes and requires a local display or X11 forwarding for the OpenCV preview; the orange-pen profile (`--pen orange`) requires a centered `.ply` mesh in metres (local +Z along the shaft) via `PEN_MESH`.
- **Checkpoint**: Run `git lfs pull` so `checkpoints/ref_model.pt` is materialized.
- **CPU threading**: Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` in the deployment shell for stable 50 Hz timing.

## 2. Calibration and Vision

1. **Create the camera-to-palm calibration file** (hand and camera must stay rigidly fixed):

   ```bash
   cp src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.example.json \
      src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json
   ```

   Edit `src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json` (Git-ignored; override path with `FP5D_CALIBRATION=/path/to/file.json`):
   - `serial`: USB serial string matching the connected RealSense D435i (query with `rs-enumerate-devices -s`).
   - `T_palm_color_m`: 4×4 SE(3) matrix mapping points **from the RealSense color optical frame to the USD `right_palm_link` body** in metres (`p_palm = T_palm_color_m @ p_color`, orthogonal rotation with `det = +1`). Check `right_palm_link` in `src/unitree_dex5s_pen_spin/assets/resources/dex5s_right/dex5s_right_hand.usd` for its exact origin and axes. The ZMQ pose stream labels this frame `"palm_link"`; that label corresponds to the USD `right_palm_link` body.
   - `K` (optional): 3×3 color intrinsic matrix. If present, it is strictly verified against the live 640×480 stream; omit `K` (as in the template) to use the camera's active SDK intrinsics directly. The color stream must have zero distortion coefficients and a `1 mm` depth scale.

   Update this file whenever the camera or hand moves. Mount the RealSense D435i roughly centered overhead (~`65–70 cm` above `right_palm_link`), and during `READY` verify that the static pen distance to reference is small (`< 10 mm`) before starting.

2. **Start the FP5D pose observer** on `tcp://127.0.0.1:5565`:

   ```bash
   # Default click seeding:
   scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring
   # Optional SAM 3 click-free seeding (use --model small on 24 GB GPUs):
   scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring --seed sam3 --model small
   ```

   In `--pen cylinder` mode, an OpenCV preview window opens. With default `--seed click` (`FP5D_SEED=click`), left-click starts selection/edit mode, right-click excludes pixels, `R` resets, and `Enter` confirms the mask (`Q` exits). With `--seed sam3` (`FP5D_SEED=sam3`), wait until the preview shows the pen detected and poses publishing (`R` resets and re-triggers detection).

3. **Verify the palm-frame pose stream**:

   ```bash
   scripts/fp5d.sh check --clip clip_002
   ```

   Confirm the printed palm-frame pose, reference distance/angle, and pose age (`--pose-max-age` defaults to `500 ms`).

### Optional: Camera-Only Preview (No Calibration or Simulator)

Test D435i + SAM 3 + SAM 2.1 + FoundationPose tracking before calibrating or connecting the hand:

```bash
PEN_MESH=/path/to/pen.ply scripts/fp5d.sh observe --pen orange --preview-only
scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring --preview-only  # 18 mm
scripts/fp5d.sh observe --pen cylinder --cylinder-type pink-ends --preview-only   # 16 mm
```

Observer options:
- **Seeding & SAM 2.1**: `--seed click|sam3` (default `click`; `sam3` is `--pen cylinder` only), `--sam3-ckpt PATH`, `--sam3-prompts "pen,marker,stick"`, `--sam3-threshold 0.35`, `--palm-radius-m`, `--detect-interval`, `--model {tiny,small,base_plus,large}` (default `large`; use `small` with `--seed sam3` on 24 GB GPUs).
- **Registration & tracking**: `--track-refine 0` (default; per-frame `register()`; `--track-refine 2 --sam-interval 2` enables experimental continuous tracking), `--sam-interval 1` (default; SAM 2.1 every frame).
- **Bicolor shaft alignment**: `--color-align` (optional in `--pen cylinder` mode for bicolor pens such as 18 mm `black-ring`, off by default; emits `"directed": true` on unoccluded bicolor frames so `deploy` preserves shaft orientation across fast spins without any extra `deploy` flag, while undirected or occluded frames use angular-velocity extrapolation).
- **Diagnostics**: `--preview-port PORT` (HTTP JPEG stream serving `/frame.jpg`, `/raw.jpg`, and `/health`; `0` disables), `--metrics NEW.csv`.

### Optional: Simulation Playback with Live Camera Poses

Test the live pose stream in Newton + Viser before energizing the physical hand (only the actor's pen observation is replaced; the hand and contacts stay simulated):

```bash
scripts/fp5d.sh play --reference
```

Run this with the Isaac Lab `python` active (`fp5d.sh play` uses `python`, not `FP5D_PYTHON`, and requires `pyzmq`). Use the same `--clip` (default `clip_002`) for `observe`, `check`, and `play`. Playback pauses if pose age exceeds `500 ms`.

`scripts/deploy.sh run` accepts any `--clip` independently of `scripts/fp5d.sh observe --clip`, whereas `scripts/fp5d.sh check` and `scripts/fp5d.sh play` require matching `--clip`.

### Optional: Live 3D Viser Mirror (CPU-Only)

Mirror the physical hand and tracked pen in the browser without a GPU or a second DDS client (`view_kinematics.py` requires `viser`, `usd-core`/`pxr`, and `scipy`; `--live` adds `pyzmq`, and `--dds-interface` adds `unitree_sdk2py` or `--sdk-path`):

```bash
python view_kinematics.py --live --pose-endpoint tcp://127.0.0.1:5565 \
  --frame-endpoint tcp://127.0.0.1:5566
```

This built-in Viser live mirror renders the repository's `dex5s_right_hand.usd` using the measured 22-joint `q` included in the `deploy.py run --frame-endpoint` broadcast, follows the active clip automatically, and provides browser toggles for the ghost reference hand and pen. When `deploy.py` is not running, pass `--dds-interface lo` to subscribe passively to the hand's DDS state instead.

## 3. Bench Bring-Up

Run with the hand clear of the pen and surroundings.

1. **Read-only probe** (verifies DDS connection, all 22 motors, joint order, temperatures, and faults without moving):

   ```bash
   scripts/deploy.sh probe --dds-interface lo --domain-id 0
   ```

2. **Single-joint motion probe** (verifies wire mapping and sign, one joint at a time):

   ```bash
   scripts/deploy.sh probe --joint right_index_finger_roll1_joint --amplitude 0.05 --confirm
   ```

   Requires `--joint`, `--amplitude` in `(0, 0.2]` rad, and `--confirm`. Eases the joint by `+amplitude` over `1 s`, returns over `1 s`, and releases.

## 4. Dry Check

Validate the LFS checkpoint, observation/action contract, reference clip, and live placement gate without commanding the hand:

```bash
scripts/deploy.sh check --checkpoint checkpoints/ref_model.pt --clip clip_002 \
  --pose-endpoint tcp://127.0.0.1:5565
```

Exits non-zero if the pen placement exceeds the frame-0 gate (`≤ 5 cm` position, `≤ 60°` shaft angle).

## 5. Live Launch

Start in three terminals in this order:

1. **DDS daemon** (if not already running):

   ```bash
   dex5_lonicera -D -C -H right -i lo -f 200
   ```

2. **FP5D observer** (seed as in §2; pass `--seed sam3 --model small` for SAM 3 auto-seeding on 24 GB GPUs):

   ```bash
   scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring
   ```

3. **Policy deployment**:

   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     scripts/deploy.sh run --checkpoint checkpoints/ref_model.pt --clip clip_002 \
       --pose-endpoint tcp://127.0.0.1:5565 --dds-interface lo --domain-id 0
   ```

### Key Options and Defaults

- **Control & gains**: 50 Hz loop, `kp=2.0`, `kd=0.10` (`--kp`, `--kd`), matching the training nominal gains and verified real-robot baseline. Optional per-group overrides: `--large-kp`/`--large-kd` (8 proximal motors) and `--roll1-kp`/`--roll1-kd` (4 finger `roll1` joints, takes precedence).
- **Warm-up & guards**: `--move-seconds 2.0`, `--hold-seconds 2.0` (`--hold-ramp-seconds 0.2`, `--hold-max-speed 1.5`), `--max-tracking-lead 0.40` (rad on finger `roll1`, `0` disables), `--temperature-limit 120.0` (°C; consider a lower limit on initial tests), `--pose-max-age 0.50` (s).
- **Stop behavior**: Immediate zero-torque release (`mode=0`) by default; pass `--return-neutral` (`--ease-seconds 2.0`) to ease to neutral on operator stops and non-hardware faults (see State Machine & E-Stop below).
- **Engine, logging & streaming**: `--engine {torch,onnx}` (or `scripts/deploy.sh export-onnx --checkpoint ... --output model.onnx`), `--log PATH` (accepts a `.npz` file path or output directory writing `<timestamp>_<clip>.npz`), `--frame-endpoint tcp://127.0.0.1:5566` (optional ZeroMQ `PUB` status stream carrying `clip`, `phase`, `frame`, `timestamp`, and measured 22-joint `q`), `--no-wait` (auto-start on valid placement).

### State Machine & E-Stop

`INIT -> RAMP_TO_START -> READY -> HOLD -> TRACK -> DONE` (or `RETURN_NEUTRAL -> DONE` on operator stops with `--return-neutral`; faults terminate in `ESTOP`):

1. **`INIT`**: Connects DDS and FP5D, checks temperature and takeover limits (`0.15 rad`). Failures before the first command release nothing and send zero motor packets.
2. **`RAMP_TO_START`**: Smoothly moves from measured `q` to reference frame 0 (automatically splays fingers first if starting from a closed pose).
3. **`READY`**: Holds frame 0 at 50 Hz while printing live placement guidance (`pen dist=... angle=...`). Place the pen and press **`c` or `Enter`** to start (non-TTY stdin reads complete lines); press **`b` or `q`** (or `Ctrl+C`) at any time to stop.
4. **`HOLD` → `TRACK`**: Runs a `2.0 s` policy warm-up hold on frame 0, then tracks the clip at 50 Hz until completion.
5. **Safety & release**: Hand/DDS faults, over-temperature, loop overruns (`> 0.1 s`), stale/protocol pose faults, `PenDropFault`, or a signal stop the loop. By default, motors release immediately (`mode=0`); with `--return-neutral`, operator stops, `PoseFault`/`PoseTimeout`, and `LoopOverrun` ease to neutral before releasing (faults still terminate in `ESTOP`), while `HandFault`, `PenDropFault`, and a second signal release immediately. `SIGTSTP` is ignored while armed, and release/close always run in `finally`. Keep the physical e-stop reachable whenever the hand is energized.

## 6. Troubleshooting

| Symptom | Check and action |
| --- | --- |
| Stale or protocol pose fault | Confirm `fp5d.sh observe` is running and publishing on port `5565`. Verify `dex5s_palm_color.json` and tune `--pose-max-age` if needed. |
| Pose placement rejected | Adjust pen position (`≤ 5 cm`) and shaft angle (`≤ 60°`) toward reference frame 0, then press `c` or `Enter` again. |
| Reversed pen axis / wrong direction | Check `--clip`, `T_palm_color_m` frame convention, and verify joint signs with `deploy.sh probe`. |
| No DDS state / timeout | Confirm `dex5_lonicera` is running on `lo` / domain `0`, only one DDS client is connected, and `--sdk-path` is set if needed. |
| Finger zero points shifted after power cycle or USB disconnect | Check `encoder gap list` in the `dex5_lonicera` startup log and re-run `-k` zeroing if any joint exceeds ~`0.03 rad` (see §1). |
| Motor / hand error or over-temp | Inspect faults via `deploy.sh probe --read-only`; let motors cool and verify clearance/gains before retrying. |
| Loop overrun | Close CPU-heavy processes and verify `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` is set. |
| LFS pointer / asset mismatch | Run `git lfs pull` to materialize `checkpoints/ref_model.pt` and verify checkpoint provenance matches the repo assets. |
| SAM 3 fails to seed or misses pen | Verify `SAM3_ROOT` (or `../sam3`) and `sam3.pt` at `SAM3_CKPT` (default `~/.cache/sam3/sam3.pt`); confirm Hugging Face gated license acceptance and authentication or use the ModelScope mirror; adjust `--sam3-prompts` / `--sam3-threshold`; press `R` to re-acquire, left-click the pen shaft, or use the default `--seed click`. |
