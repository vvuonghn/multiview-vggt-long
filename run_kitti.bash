#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

data_root="/home/vuongho/workplace/dataset/avg-kitti/dataset/sequences"
output_root="exps/kitti-multiview"
config_path="configs/multiview-kitti.yaml"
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

    python vggt-long-multiview.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --save_dir "${scene_run_dir}"
done
