# Real-Robot Deployment

This guide runs the 50 Hz pen-spin policy on the Unitree Dex5s right hand using the RealSense D435i pen pose stream.

## 1. Prerequisites

- **Dex5s hand & Unitree SDK**: A rigidly mounted Unitree Dex5s right hand and a reachable physical e-stop or power cut-off. Download and install the Unitree Dex5-S driver (`dex5_lonicera`) and Python SDK (`unitree_sdk2py`) following the official [Unitree Dex5-S SDK Guide](https://support.unitree.com/home/en/Dex5-S_Development_Guide/Dex5-S%20SDK).
- **DDS daemon**: Start `dex5_lonicera` for the right hand on interface `lo`, domain `0`, at `200 Hz` (avoids Python DDS GIL saturation):
  ```bash
  dex5_lonicera -D -C -H right -i lo -f 200
  ```
  Keep only one DDS client connected at a time. Pass `-k` only during initial zeroing calibration; omit it for routine startups.
- **Deployment Python environment**: `Python >= 3.10`, `NumPy >= 2.0`, `PyTorch` (CPU is sufficient), `PyZMQ`, and `unitree_sdk2py` (or pass `--sdk-path`), plus optional `onnx` and `onnxruntime` for `--engine onnx`. Note that `requirements.txt` is for Isaac Lab training only and does not include these packages. Set `DEPLOY_PYTHON` if `python` is not your deployment interpreter.
- **Vision stack (`scripts/fp5d.sh`)**: A rigidly mounted RealSense D435i with SAM 2.1 + FoundationPose:
  1. **FoundationPose**: Clone [FoundationPose inference library](https://github.com/nvidia-isaac/foundation-pose-inference-library/tree/89dd4cfec75f944b9fca52d9cb282725f1666c12) and follow its README to build the C++/TensorRT shared library and Python bindings, and place the exported/downloaded `refiner_net.onnx` and `score_net.onnx` under `$FP_ROOT/weights/`.
  2. **SAM 2.1**: Clone [Point-to-Pose](https://github.com/tzuyuan/point-to-pose/tree/51856226610df75e5c06e8de545bd27f7c4ba99c) with [SAM2 realtime](https://github.com/Gy920/segment-anything-2-real-time/tree/e3623cda3f748df999f76db663f08da7a884a820) in `$SAM_ROOT/third_party/sam2-realtime`, install it per its README, and download `sam2.1_hiera_large.pt` (or `small` for `--model small`) from [facebookresearch/sam2](https://github.com/facebookresearch/sam2) into `$SAM_ROOT/checkpoints/sam2.1/`.
  3. **Python & environment variables**: Use a CUDA PyTorch environment with NumPy, SciPy, OpenCV ≥ 4.10, `pyrealsense2`, `pyzmq`, and FoundationPose Python bindings, then export:
     ```bash
     export FP5D_PYTHON=/path/to/vision-venv/bin/python
     export FP_ROOT=/path/to/foundation-pose-inference-library
     export SAM_ROOT=/path/to/point-to-pose
     # Optional: if libfoundation_pose_nvidia.so is outside $FP_ROOT/build-gcc13
     # export FP_LIBRARY=/path/to/libfoundation_pose_nvidia.so
     ```
  4. **Pen mesh**: `--pen cylinder` uses built-in 18 mm (`black-ring`) or 16 mm (`pink-ends`) cylinder meshes and requires a local display or X11 forwarding for click-to-seed selection; for custom pens (`--pen orange`), set `PEN_MESH` to a centered `.ply` mesh in metres (local +Z along the shaft).
- **Checkpoint**: Run `git lfs pull` so `checkpoints/ref_model.pt` is materialized.
- **CPU threading**: Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` in the deployment shell for stable 50 Hz timing.

## 2. Calibration and Vision

1. **Create the camera-to-palm calibration file** (hand and camera must stay rigidly fixed):

   ```bash
   cp src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.example.json \
      src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json
   ```

   Edit `src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json` (Git-ignored; override path with `FP5D_CALIBRATION=/path/to/file.json`):
   - `serial`: USB serial string matching the connected RealSense D435i.
   - `T_palm_color_m`: 4×4 SE(3) matrix mapping points **from the RealSense color optical frame to `palm_link`** in metres (`p_palm = T_palm_color_m @ p_color`, orthogonal rotation with `det = +1`). Check `palm_link` in `src/unitree_dex5s_pen_spin/assets/resources/dex5s_right/dex5s_right_hand.usd` for its exact origin and axes.
   - `K` (optional): 3×3 color intrinsic matrix. If present, it is strictly verified against the live 640×480 stream; omit `K` (as in the template) to use the camera's active SDK intrinsics directly. The color stream must have zero distortion coefficients and a `1 mm` depth scale.

   Update this file whenever the camera or hand moves.

2. **Start the FP5D pose observer** on `tcp://127.0.0.1:5565`:

   ```bash
   scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring
   ```

   In `--pen cylinder` mode, an OpenCV window opens: left-click the pen shaft to include, right-click to exclude, and press `Enter` to start tracking and publishing (`R` resets, `Q` exits).

3. **Verify the palm-frame pose stream**:

   ```bash
   scripts/fp5d.sh check --clip clip_002
   ```

   Confirm the printed palm-frame pose, reference distance/angle, and pose age (`--pose-max-age` defaults to `500 ms`).

### Optional: Camera-Only Preview (No Calibration or Simulator)

Test D435i + SAM 2.1 + FoundationPose tracking before calibrating or connecting the hand:

```bash
scripts/fp5d.sh observe --pen orange --preview-only
scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring --preview-only  # 18 mm
scripts/fp5d.sh observe --pen cylinder --cylinder-type pink-ends --preview-only   # 16 mm
```

Useful flags: `--model large|small`, `--track-refine 2`, `--sam-interval 2`, and `--metrics NEW.csv`.

### Optional: Simulation Playback with Live Camera Poses

Test the live pose stream in Newton + Viser before energizing the physical hand (only the actor's pen observation is replaced; the hand and contacts stay simulated):

```bash
scripts/fp5d.sh play --reference
```

Run this in the Isaac Lab environment (with `pyzmq` installed). Use the same `--clip` (default `clip_002`) for `observe`, `check`, and `play`. Playback pauses if pose age exceeds `500 ms`.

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

2. **FP5D observer**:

   ```bash
   scripts/fp5d.sh observe --pen cylinder --cylinder-type black-ring
   ```

   Click the pen shaft in the OpenCV window and press `Enter` so poses are publishing before starting `deploy.sh run`.

3. **Policy deployment**:

   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     scripts/deploy.sh run --checkpoint checkpoints/ref_model.pt --clip clip_002 \
       --pose-endpoint tcp://127.0.0.1:5565 --dds-interface lo --domain-id 0
   ```

### Key Options and Defaults

- **Control & gains**: 50 Hz loop, `kp=2.2`, `kd=0.08` (`--kp`, `--kd`). Optional per-group overrides: `--large-kp`/`--large-kd` (8 proximal motors) and `--roll1-kp`/`--roll1-kd` (4 finger `roll1` joints, takes precedence).
- **Warm-up & guards**: `--move-seconds 2.0`, `--hold-seconds 2.0` (`--hold-ramp-seconds 0.2`, `--hold-max-speed 1.5`), `--max-tracking-lead 0.40` (rad on finger `roll1`, `0` disables), `--temperature-limit 120.0` (°C; consider a lower limit on initial tests), `--pose-max-age 0.50` (s).
- **Stop behavior**: By default, stopping releases motors immediately in place (`mode=0`). Pass `--return-neutral` (`--ease-seconds 2.0`) to smoothly return to neutral before releasing.
- **Engine, logging & streaming**: `--engine {torch,onnx}` (or `scripts/deploy.sh export-onnx --checkpoint ... --output model.onnx`), `--log PATH` (writes compressed `.npz` telemetry), `--frame-endpoint tcp://127.0.0.1:5566` (optional ZeroMQ `PUB` status stream), `--no-wait` (auto-start on valid placement).

### State Machine & E-Stop

`INIT -> RAMP_TO_START -> READY -> HOLD -> TRACK -> DONE` (or `RETURN_NEUTRAL -> DONE` with `--return-neutral`; `ESTOP` on fault/signal):

1. **`INIT`**: Connects DDS and FP5D, checks temperature and takeover limits (`0.15 rad`). Failures before the first command release nothing and send zero motor packets.
2. **`RAMP_TO_START`**: Smoothly moves from measured `q` to reference frame 0 (automatically splays fingers first if starting from a closed pose).
3. **`READY`**: Holds frame 0 at 50 Hz while printing live placement guidance (`pen dist=... angle=...`). Place the pen and press **`c` or `Enter`** to start; press **`b` or `q`** (or `Ctrl+C`) at any time to stop.
4. **`HOLD` → `TRACK`**: Runs a `2.0 s` policy warm-up hold on frame 0, then tracks the clip at 50 Hz until completion.
5. **Safety & release**: Hand/DDS faults, over-temperature, loop overruns (`> 0.1 s`), stale/protocol pose faults, `PenDropFault`, or a second signal immediately release motors (`mode=0`). `SIGTSTP` is ignored while armed, and release/close always run in `finally`. Keep the physical e-stop reachable whenever the hand is energized.

## 6. Troubleshooting

| Symptom | Check and action |
| --- | --- |
| Stale or protocol pose fault | Confirm `fp5d.sh observe` is running and publishing on port `5565`. Verify `dex5s_palm_color.json` and tune `--pose-max-age` if needed. |
| Pose placement rejected | Adjust pen position (`≤ 5 cm`) and shaft angle (`≤ 60°`) toward reference frame 0, then press `c` or `Enter` again. |
| Reversed pen axis / wrong direction | Check `--clip`, `T_palm_color_m` frame convention, and verify joint signs with `deploy.sh probe`. |
| No DDS state / timeout | Confirm `dex5_lonicera` is running on `lo` / domain `0`, only one DDS client is connected, and `--sdk-path` is set if needed. |
| Motor / hand error or over-temp | Inspect faults via `deploy.sh probe --read-only`; let motors cool and verify clearance/gains before retrying. |
| Loop overrun | Close CPU-heavy processes and verify `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` is set. |
| LFS pointer / asset mismatch | Run `git lfs pull` to materialize `checkpoints/ref_model.pt` and verify checkpoint provenance matches the repo assets. |
