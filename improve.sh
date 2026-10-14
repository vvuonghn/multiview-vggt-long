#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda is not available on PATH." >&2
    exit 1
fi
eval "$(conda shell.bash hook)"
conda activate vggt-long
python_bin="${PYTHON_BIN:-python}"
data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
source_output_root="${WAYMO_OUTPUT_ROOT:-${repo_root}/exps/waymo-multiview/improve/full-joint-adaptive}"
pose_output_root="${POSE_OUTPUT_ROOT:-${repo_root}/tools/campose/Pose-improve}"

models=(VGGT VGGT-Omega Pi3 Map)
scenes=(
  16345319168590318167
  183829460855609442
  3156155872654629090
  3461811179177118163
  4058410353286511411
  5200186706748209867
  6104545334635651714
)

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-32}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-32}"

for model in "${models[@]}"; do
    echo "================ MODEL: ${model} ================"
    for scene in "${scenes[@]}"; do
        echo "---------- ${model} / ${scene} ----------"
        DATA_ROOT="${data_root}" \
        OUTPUT_ROOT="${source_output_root}" \
        POSE_OUTPUT_ROOT="${pose_output_root}" \
        PYTHON_BIN="${python_bin}" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
        bash run_single.sh waymo "${scene}" "${model}"
    done

    echo "================ SUMMARY: ${model} ================"
    "${python_bin}" scripts/summarize_eval_metrics.py \
        "${source_output_root}/${model}"
done

echo "Full Waymo run completed for: ${models[*]}"
