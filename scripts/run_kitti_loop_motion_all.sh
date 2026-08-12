#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/vuongho/miniconda3/envs/vggt-long/bin/python}"
data_root="${KITTI_DATA_ROOT:-data/kitti/sequences}"
poses_root="${KITTI_POSES_ROOT:-data/kitti/poses}"
config_path="${CONFIG_PATH:-configs/multiview-kitti-turn.yaml}"
output_root="${OUTPUT_ROOT:-exps/kitti-debug}"
max_width="${MAX_WIDTH:-640}"
motion_workers="${MOTION_WORKERS:-$(nproc)}"
opencv_threads_per_worker="${OPENCV_THREADS_PER_WORKER:-1}"
plot_radius="${PLOT_RADIUS:-5}"
video_frame_step="${VIDEO_FRAME_STEP:-2}"
video_fps="${VIDEO_FPS:-15}"
start_sequence="${START_SEQUENCE:-00}"
gpu_id="${GPU_ID:-0}"
mpl_dir="${MPLCONFIGDIR:-/tmp/matplotlib-kitti-loop-motion}"

mkdir -p "${mpl_dir}"
export MPLCONFIGDIR="${mpl_dir}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONUNBUFFERED=1

for sequence in {00..10}; do
    if [[ "${sequence}" < "${start_sequence}" ]]; then
        continue
    fi
    image_dir="${data_root}/${sequence}/image_2"
    poses_path="${poses_root}/${sequence}.txt"
    output_dir="${output_root}/${sequence}"
    mkdir -p "${output_dir}"

    echo "[KITTI all] sequence=${sequence}: estimating image-only motion"
    "${python_bin}" utils/motion.py \
        --image_dir "${image_dir}" \
        --poses "${poses_path}" \
        --max_width "${max_width}" \
        --workers "${motion_workers}" \
        --opencv_threads_per_worker "${opencv_threads_per_worker}" \
        --output "${output_dir}/motion.png" \
        --csv "${output_dir}/motion.csv"

    echo "[KITTI all] sequence=${sequence}: detecting and filtering loops"
    "${python_bin}" -m utils.loop \
        --image_dir "${image_dir}" \
        --motion_profile "${output_dir}/motion.csv" \
        --config "${config_path}" \
        --output "${output_dir}/loop_closures_motion.txt" \
        --poses "${poses_path}" \
        --plot "${output_dir}/loop_closures_motion_decisions.png" \
        --plot_radius "${plot_radius}"

    echo "[KITTI all] sequence=${sequence}: rendering causal debug video"
    "${python_bin}" scripts/visualize_kitti_motion_loop_causal.py \
        --image_dir "${image_dir}" \
        --motion_csv "${output_dir}/motion.csv" \
        --poses "${poses_path}" \
        --kept_loops "${output_dir}/loop_closures_motion.txt" \
        --rejected_loops "${output_dir}/loop_closures_motion_rejected_stop.txt" \
        --output "${output_dir}/causal_motion_loop.mp4" \
        --preview "${output_dir}/causal_motion_loop_preview.png" \
        --frame_step "${video_frame_step}" \
        --fps "${video_fps}"

    echo "[KITTI all] sequence=${sequence}: complete"
done

echo "[KITTI all] completed sequences 00-10: ${output_root}"
