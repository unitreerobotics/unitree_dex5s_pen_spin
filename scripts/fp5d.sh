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
    sam=${SAM_ROOT:?Set SAM_ROOT to the point-to-pose checkout}
    export FP_LIBRARY="${FP_LIBRARY:-$fp/build-gcc13/libfoundation_pose_nvidia.so}"
    export PYTHONPATH="$sam/third_party/sam2-realtime:$fp/python/src:$PYTHONPATH"
    export LD_LIBRARY_PATH="$fp/third_party/compiler/lib:$fp/third_party/tensorrt/tensorrt_libs:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    mesh_args=()
    if [[ -n ${PEN_MESH:-} ]]; then mesh_args=(--mesh "$PEN_MESH"); fi
    exec "$vision" -m "$module.observer" --calibration "$calibration" --fp-root "$fp" \
      --sam-root "$sam" "${mesh_args[@]}" --port "$port" --clip "$clip" "$@"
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
