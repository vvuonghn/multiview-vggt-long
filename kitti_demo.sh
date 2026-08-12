#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# -----------------------------------------------------------------------------
# Configuration: edit only this section.
# -----------------------------------------------------------------------------

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

data_root="data/kitti/sequences"
gt_poses_root="data/kitti/poses"
output_root="exps/kitti-turn-aware"
config_path="configs/multiview-kitti-turn.yaml"

camera_order="image_2,image_3"
motion_camera="image_2"
loop_camera="image_2"
traj_camera="image_2"

motion_max_width=640
motion_workers="$(nproc)"
opencv_threads_per_worker=1
loop_plot_radius=5
chunk_offset_m=1.5
chunk_zoom_frames=500
chunk_plot_dpi=300
causal_video_frame_step=2
causal_video_fps=15

# true: only motion + chunks + loops; false: also reconstruct and evaluate.
frontend_only=false

# Uncomment the KITTI sequences that you want to run.
scene_ls=(
    00
    01
    02
    03
    04
    05
    06
    07
    08
    09
    10
)

# One timestamp groups all selected sequences in the same experiment.
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
run_root="${output_root}/${run_time}"

# -----------------------------------------------------------------------------
# Pipeline: motion -> chunks -> loops -> reconstruction -> evaluation.
# -----------------------------------------------------------------------------

if [[ ! -f "${config_path}" ]]; then
    echo "[KITTI Demo] Config file not found: ${config_path}" >&2
    exit 1
fi
if [[ ${#scene_ls[@]} -eq 0 ]]; then
    echo "[KITTI Demo] scene_ls is empty" >&2
    exit 1
fi

for scene in "${scene_ls[@]}"; do
    echo "------------ KITTI sequence ${scene}"

    image_dir="${data_root}/${scene}"
    gt_pose_path="${gt_poses_root}/${scene}.txt"
    scene_run_dir="${run_root}/${scene}"

    if [[ ! -d "${image_dir}/image_2" || ! -d "${image_dir}/image_3" ]]; then
        echo "[KITTI Demo] Missing stereo images under: ${image_dir}" >&2
        exit 1
    fi
    if [[ ! -f "${gt_pose_path}" ]]; then
        echo "[KITTI Demo] Ground-truth poses not found: ${gt_pose_path}" >&2
        exit 1
    fi

    mkdir -p "${scene_run_dir}"

    motion_csv="${scene_run_dir}/motion.csv"
    chunk_plan="${scene_run_dir}/chunk_plan.csv"
    loop_closures="${scene_run_dir}/loop_closures_motion.txt"

    echo "[KITTI Demo] 1/6 estimating fresh image-only motion"
    python utils/motion.py \
        --image_dir "${image_dir}/${motion_camera}" \
        --poses "${gt_pose_path}" \
        --max_width "${motion_max_width}" \
        --workers "${motion_workers}" \
        --opencv_threads_per_worker "${opencv_threads_per_worker}" \
        --output "${scene_run_dir}/motion.png" \
        --csv "${motion_csv}" \
        2>&1 | tee "${scene_run_dir}/motion.log"

    echo "[KITTI Demo] 2/6 planning and visualizing chunks"
    python scripts/visualize_kitti_turn_chunks.py \
        --sequence_dir "${image_dir}" \
        --poses "${gt_pose_path}" \
        --config "${config_path}" \
        --motion_profile "${motion_csv}" \
        --camera "${motion_camera}" \
        --chunk_offset_m "${chunk_offset_m}" \
        --chunk_zoom_frames "${chunk_zoom_frames}" \
        --chunk_dpi "${chunk_plot_dpi}" \
        --debug \
        --output "${scene_run_dir}/chunk.png" \
        2>&1 | tee "${scene_run_dir}/chunk.log"

    echo "[KITTI Demo] 3/6 detecting SALAD loops and filtering STOP"
    python -m utils.loop \
        --image_dir "${image_dir}/${loop_camera}" \
        --motion_profile "${motion_csv}" \
        --config "${config_path}" \
        --output "${loop_closures}" \
        --poses "${gt_pose_path}" \
        --plot "${scene_run_dir}/loop_closures_motion_decisions.png" \
        --plot_radius "${loop_plot_radius}" \
        2>&1 | tee "${scene_run_dir}/loop.log"

    echo "[KITTI Demo] 4/6 rendering causal motion/loop video"
    python scripts/visualize_kitti_motion_loop_causal.py \
        --image_dir "${image_dir}/${motion_camera}" \
        --motion_csv "${motion_csv}" \
        --poses "${gt_pose_path}" \
        --kept_loops "${loop_closures}" \
        --rejected_loops "${scene_run_dir}/loop_closures_motion_rejected_stop.txt" \
        --output "${scene_run_dir}/causal_motion_loop.mp4" \
        --preview "${scene_run_dir}/causal_motion_loop_preview.png" \
        --frame_step "${causal_video_frame_step}" \
        --fps "${causal_video_fps}" \
        2>&1 | tee "${scene_run_dir}/causal_motion_loop.log"

    if [[ "${frontend_only}" == "true" ]]; then
        echo "[KITTI Demo] frontend completed: ${scene_run_dir}"
        continue
    fi

    echo "[KITTI Demo] 5/6 reconstructing from the saved frontend artifacts"
    python vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --loop_camera "${loop_camera}" \
        --traj_camera "${traj_camera}" \
        --motion_profile "${motion_csv}" \
        --chunk_plan "${chunk_plan}" \
        --precomputed_loop_closures "${loop_closures}" \
        --save_dir "${scene_run_dir}" \
        2>&1 | tee "${scene_run_dir}/reconstruction.log"

    echo "[KITTI Demo] 6/6 evaluating trajectory"
    python eval/eval_kitti.py \
        --GT "${gt_pose_path}" \
        --pred "${scene_run_dir}" \
        --camera_order "${camera_order}" \
        --traj_camera "${traj_camera}" \
        --eval_traj_ply_path "${scene_run_dir}/eval_traj.ply" \
        2>&1 | tee "${scene_run_dir}/evaluation.log"

    echo "[KITTI Demo] completed: ${scene_run_dir}"
done

echo "[KITTI Demo] all selected sequences completed: ${run_root}"
