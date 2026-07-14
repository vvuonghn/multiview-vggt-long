#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

data_root="/home/vuongho/workplace/dataset/avg-kitti/dataset/sequences"
output_root="exps/kitti-multiview"
config_path="configs/multiview-kitti.yaml"
camera_order="image_2,image_3" # KITTI color stereo: image_2=left, image_3=right
loop_camera="image_2"
traj_camera="image_2"
video_fps=8
video_width=1920
video_height=1080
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

    python vis/vis_kitti.py \
        --image_dir "${image_dir}" \
        --pred "${scene_run_dir}" \
        --out "${scene_run_dir}/kitti_multiview.mp4" \
        --cameras "${camera_order}" \
        --fps "${video_fps}" \
        --width "${video_width}" \
        --height "${video_height}"
done
