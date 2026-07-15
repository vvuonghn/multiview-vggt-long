#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

data_root="data/kitti/sequences"
output_root="exps/kitti-multiview"
run_root="${output_root}/offline-opt"
config_path="configs/multiview-kitti-offline.yaml"
camera_order="image_2,image_3" # KITTI color stereo: image_2=left, image_3=right
loop_camera="image_2"
traj_camera="image_2"
video_fps=8
video_width=1920
video_height=1080
pc_camera_offset="0 0 -8"
pc_fov_scale=0.65
pc_max_depth=90
pc_point_radius=1

format_duration() {
    local total_seconds="$1"
    printf "%02d:%02d:%02d" \
        "$((total_seconds / 3600))" \
        "$(((total_seconds % 3600) / 60))" \
        "$((total_seconds % 60))"
}

log_duration() {
    local label="$1"
    local start_time="$2"
    local log_path="$3"
    local end_time
    local elapsed
    local formatted
    end_time="$(date +%s)"
    elapsed="$((end_time - start_time))"
    formatted="$(format_duration "${elapsed}")"
    echo "[Timing] ${label}: ${formatted}"
    echo "[Timing] ${label}: ${formatted}" >> "${log_path}"
}

scene_ls=(
    # 00
    # 01
    # 02
    # 03
    # 04
    # 05
    # 06
    07
    # 08
    # 09
    # 10
)

for scene in "${scene_ls[@]}"; do
    echo "------------ KITTI sequence ${scene}"

    image_dir="${data_root}/${scene}"
    scene_run_dir="${run_root}/${scene}"
    mkdir -p "${scene_run_dir}"
    timing_log="${scene_run_dir}/timings.log"
    : > "${timing_log}"

    # Step 1a: run DINO/SALAD loop detection and cache regular/loop VGGT chunks.
    # Comment this command after build_features/vggt/chunks/*.npy and
    # build_features/vggt/chunk_metadata.json exist.
    step_start="$(date +%s)"
    python vggt-long-multiview-offline.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --loop_camera "${loop_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${scene_run_dir}" \
        --build_features
    log_duration "build_features" "${step_start}" "${timing_log}"

    # Step 1b: load cached build_features outputs, then run Sim3 and Rig-aware.
    # Comment this command while generating only the cache.
    step_start="$(date +%s)"
    python vggt-long-multiview-offline.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --loop_camera "${loop_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${scene_run_dir}" \
        --optimize
    log_duration "optimize" "${step_start}" "${timing_log}"

    # Step 2: visualize the optimized offline result.
    step_start="$(date +%s)"
    python vis/vis_kitti.py \
        --pred "${scene_run_dir}/optimize" \
        --out "${scene_run_dir}/optimize/kitti_multiview.mp4" \
        --cameras "${camera_order}" \
        --fps "${video_fps}" \
        --width "${video_width}" \
        --height "${video_height}" \
        --pc-camera-offset ${pc_camera_offset} \
        --pc-fov-scale "${pc_fov_scale}" \
        --max-depth "${pc_max_depth}" \
        --point-radius "${pc_point_radius}"
    log_duration "vis" "${step_start}" "${timing_log}"
done
