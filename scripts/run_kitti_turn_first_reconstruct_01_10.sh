#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/vuongho/miniconda3/envs/vggt-long/bin/python}"
gpu_id="${GPU_ID:-1}"
run_id="${RUN_ID:-2026-08-11-single-motion}"
config_path="${CONFIG_PATH:-configs/multiview-kitti-turn.yaml}"
debug_root="${DEBUG_ROOT:-exps/kitti-debug}"
output_root="${OUTPUT_ROOT:-exps/kitti-turn-aware}"
reuse_results="${REUSE_RESULTS:-0}"

mkdir -p "${output_root}/${run_id}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONUNBUFFERED=1

for sequence in {01..10}; do
    debug_dir="${debug_root}/${sequence}"
    motion_csv="${debug_dir}/motion.csv"
    chunk_plan="${debug_dir}/chunk_plan.csv"
    chunk_plot="${debug_dir}/chunk.png"
    loop_file="${debug_dir}/loop_closures_motion.txt"
    result_dir="${output_root}/${run_id}/${sequence}"
    metrics_file="${result_dir}/evaluation_metrics.json"

    if [[ "${reuse_results}" == "1" && -f "${metrics_file}" ]]; then
        echo "[KITTI Batch] sequence=${sequence}: score already exists, skipping"
        continue
    fi

    mkdir -p "${debug_dir}" "${result_dir}"
    echo "[KITTI Batch] sequence=${sequence}: estimating image-only motion"
    "${python_bin}" utils/motion.py \
        --image_dir "data/kitti/sequences/${sequence}/image_2" \
        --poses "data/kitti/poses/${sequence}.txt" \
        --max_width 640 \
        --workers 8 \
        --opencv_threads_per_worker 2 \
        --output "${debug_dir}/motion.png" \
        --csv "${motion_csv}"

    echo "[KITTI Batch] sequence=${sequence}: planning and visualizing chunks from motion.csv"
    "${python_bin}" scripts/visualize_kitti_turn_chunks.py \
        --sequence_dir "data/kitti/sequences/${sequence}" \
        --poses "data/kitti/poses/${sequence}.txt" \
        --motion_profile "${motion_csv}" \
        --config "${config_path}" \
        --debug \
        --output "${chunk_plot}"

    echo "[KITTI Batch] sequence=${sequence}: detecting SALAD loops with STOP filter"
    "${python_bin}" -m utils.loop \
        --image_dir "data/kitti/sequences/${sequence}/image_2" \
        --motion_profile "${motion_csv}" \
        --config "${config_path}" \
        --output "${loop_file}" \
        --poses "data/kitti/poses/${sequence}.txt" \
        --plot "${debug_dir}/loop_closures_motion_decisions.png" \
        --plot_radius 5

    echo "[KITTI Batch] sequence=${sequence}: reconstructing and evaluating"
    "${python_bin}" vggt-long-multiview-parallel.py \
        --image_dir "data/kitti/sequences/${sequence}" \
        --config "${config_path}" \
        --camera_order image_2,image_3 \
        --loop_camera image_2 \
        --traj_camera image_2 \
        --motion_profile "${motion_csv}" \
        --chunk_plan "${chunk_plan}" \
        --precomputed_loop_closures "${loop_file}" \
        --save_dir "${result_dir}" \
        2>&1 | tee "${result_dir}/reconstruction.log"

    "${python_bin}" eval/eval_kitti.py \
        --GT "data/kitti/poses/${sequence}.txt" \
        --pred "${result_dir}" \
        --camera_order image_2,image_3 \
        --traj_camera image_2 \
        --eval_traj_ply_path "${result_dir}/eval_traj.ply" \
        2>&1 | tee "${result_dir}/evaluation.log"

    echo "[KITTI Batch] sequence=${sequence}: completed"
done

echo "[KITTI Batch] completed sequences 01-10"
