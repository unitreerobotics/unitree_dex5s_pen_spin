#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Vision runs separately from Isaac Lab. None of these modes connects to a hand.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
vision=${FP5D_PYTHON:-python}
module=unitree_dex5s_pen_spin.fp5d
calibration=${FP5D_CALIBRATION:-$PWD/src/unitree_dex5s_pen_spin/deploy/dex5s_palm_color.json}
port=5565
clip=clip_002
source_args=(--clip "$clip" --pose-endpoint "tcp://127.0.0.1:$port" --pose-max-age 0.50)

mode=${1:-}
if (( $# )); then shift; fi
case "$mode" in
  observe)
    fp=${FP_ROOT:?Set FP_ROOT to the foundation-pose-inference-library checkout}
    sam=${SAM_ROOT:?Set SAM_ROOT to the segment-anything-2-real-time checkout}
    if [[ -z ${FP_LIBRARY:-} ]]; then
      if [[ -f $fp/build/libfoundation_pose_nvidia.so ]]; then
        FP_LIBRARY="$fp/build/libfoundation_pose_nvidia.so"
      else
        FP_LIBRARY="$fp/build-gcc13/libfoundation_pose_nvidia.so"
      fi
    fi
    export FP_LIBRARY
    if [[ -d $sam/third_party/sam2-realtime ]]; then
      sam2_py="$sam/third_party/sam2-realtime"
    else
      sam2_py="$sam"
    fi
    export PYTHONPATH="$sam2_py:$fp/python/src:$PYTHONPATH"
    export LD_LIBRARY_PATH="$fp/third_party/compiler/lib:$fp/third_party/tensorrt/tensorrt_libs:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    mesh_args=()
    if [[ -n ${PEN_MESH:-} ]]; then mesh_args=(--mesh "$PEN_MESH"); fi
    seed=${FP5D_SEED:-click}
    seed_explicit=0
    ckpt_explicit=0
    args=("$@")
    i=0
    while (( i < ${#args[@]} )); do
      arg=${args[$i]}
      if [[ $arg == --seed ]]; then
        seed_explicit=1
        if (( i + 1 < ${#args[@]} )); then
          seed=${args[$((i + 1))]}
          i=$((i + 1))
        fi
      elif [[ $arg == --seed=* ]]; then
        seed_explicit=1
        seed=${arg#--seed=}
      elif [[ $arg == --sam3-ckpt || $arg == --sam3-ckpt=* ]]; then
        ckpt_explicit=1
      fi
      i=$((i + 1))
    done
    case "$seed" in
      click|sam3) ;;
      *)
        echo "Invalid FP5D_SEED/--seed: $seed (expected click or sam3)" >&2
        exit 1
        ;;
    esac
    sam3_args=()
    if [[ $seed == sam3 ]]; then
      if [[ -n ${SAM3_ROOT:-} && ! -d $SAM3_ROOT ]]; then
        echo "SAM3_ROOT directory not found: $SAM3_ROOT" >&2
        exit 1
      fi
      if [[ -n ${SAM3_ROOT:-} ]]; then
        export PYTHONPATH="$SAM3_ROOT:$PYTHONPATH"
      elif [[ -d $PWD/../sam3 ]]; then
        export PYTHONPATH="$PWD/../sam3:$PYTHONPATH"
      else
        echo "SAM 3 seeding requires SAM3_ROOT or $PWD/../sam3; set SAM3_ROOT or use --seed click (FP5D_SEED=click)" >&2
        exit 1
      fi
      if [[ $seed_explicit == 0 ]]; then sam3_args+=(--seed sam3); fi
      if [[ -n ${SAM3_CKPT:-} && $ckpt_explicit == 0 ]]; then sam3_args+=(--sam3-ckpt "$SAM3_CKPT"); fi
    fi
    exec "$vision" -m "$module.observer" --calibration "$calibration" --fp-root "$fp" \
      --sam-root "$sam" "${mesh_args[@]}" "${sam3_args[@]}" --port "$port" --clip "$clip" "$@"
    ;;
  check)
    exec "$vision" -m "$module.poses" "${source_args[@]}" "$@"
    ;;
  play)
    exec python play.py --checkpoint checkpoints/ref_model.pt "${source_args[@]}" "$@"
    ;;
  *)
    echo 'Usage: scripts/fp5d.sh {observe|check|play} [options]' >&2
    exit 2
    ;;
esac
