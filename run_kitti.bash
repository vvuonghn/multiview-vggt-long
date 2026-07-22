#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

data_root="data/kitti/sequences"
gt_poses_root="data/kitti/poses"
output_root="exps/kitti-multiview"
config_path="configs/multiview-kitti.yaml"
camera_order="image_2,image_3" # KITTI color stereo: image_2=left, image_3=right
loop_camera="image_2"
traj_camera="image_2"
video_fps=8
video_width=1920
video_height=1080
pc_camera="image_2"
pc_camera_offset="0 0 0"
pc_fov_scale=1.0
pc_max_points=0
pc_max_depth=90
pc_point_radius=1
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
run_root="${output_root}/${run_time}"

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

    python vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --camera_order "${camera_order}" \
        --loop_camera "${loop_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${scene_run_dir}"

    # Align the selected predicted trajectory to KITTI GT and save a
    # two-color GT-vs-pred camera mesh. This does not compute a score.
    python eval/eval_kitti.py \
        --GT "${gt_poses_root}/${scene}.txt" \
        --pred "${scene_run_dir}" \
        --camera_order "${camera_order}" \
        --traj_camera "${traj_camera}" \
        --eval_traj_ply_path "${scene_run_dir}/eval_traj.ply"

    python vis/vis_kitti.py \
        --pred "${scene_run_dir}" \
        --out "${scene_run_dir}/kitti_multiview.mp4" \
        --cameras "${camera_order}" \
        --pc-camera "${pc_camera}" \
        --fps "${video_fps}" \
        --width "${video_width}" \
        --height "${video_height}" \
        --pc-camera-offset ${pc_camera_offset} \
        --pc-fov-scale "${pc_fov_scale}" \
        --max-points "${pc_max_points}" \
        --max-depth "${pc_max_depth}" \
        --point-radius "${pc_point_radius}"
done
