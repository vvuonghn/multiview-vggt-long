#!/usr/bin/env bash
set -euo pipefail

# Reproduce the Waymo-selected joint visual multiscale method, then run the
# unchanged winner through the NuScenes gate. Each scene is stored directly
# under its dataset output root using the Waymo sequence ID or NuScenes scene ID.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

export PYTHON_BIN="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python environment is not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

waymo_config="${WAYMO_CONFIG:-configs/joint-visual-multiscale.yaml}"
nuscenes_config="${NUSCENES_CONFIG:-configs/joint-visual-multiscale-nuscenes.yaml}"
waymo_output="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview/reproduce-joint-visual-multiscale}"
nuscenes_output="${NUSCENES_OUTPUT_ROOT:-exps/nuscenes-multiview/reproduce-joint-visual-multiscale}"

waymo_scenes=(
    16345319168590318167
    183829460855609442
    3156155872654629090
    3461811179177118163
    4058410353286511411
    5200186706748209867
    6104545334635651714
)

nuscenes_scenes=(
    scene-0003
    scene-0012
    scene-0013
    scene-0036
    scene-0039
    scene-0092
    scene-0094
)

echo "Python: ${PYTHON_BIN}"
echo "CUDA device(s): ${CUDA_VISIBLE_DEVICES}"
echo "Waymo output: ${waymo_output}"
echo "NuScenes output: ${nuscenes_output}"

echo "========== Waymo: joint visual multiscale =========="
bash scripts/run_joint_visual_benchmark.sh \
    waymo \
    "${waymo_config}" \
    "${waymo_output}" \
    "${waymo_scenes[@]}"

echo "========== Waymo report =========="
"${PYTHON_BIN}" report.py --exp_root "${waymo_output}" --no_plots
"${PYTHON_BIN}" scripts/summarize_eval_metrics.py "${waymo_output}"

echo "========== NuScenes gate: unchanged Waymo winner =========="
bash scripts/run_joint_visual_benchmark.sh \
    nuscenes \
    "${nuscenes_config}" \
    "${nuscenes_output}" \
    "${nuscenes_scenes[@]}"

echo "========== NuScenes report =========="
"${PYTHON_BIN}" scripts/summarize_eval_metrics.py "${nuscenes_output}"

echo "========== Reproduction completed =========="
echo "Waymo metrics: ${waymo_output}/*/eval_metrics.json"
echo "NuScenes metrics: ${nuscenes_output}/*/eval_metrics.json"
