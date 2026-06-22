#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

dataset="waymo"
data_root="data/${dataset}"
output_root="exps/waymo-multiview"
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
run_root="${output_root}/${run_time}"
camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
front_camera="FRONT"

scene_ls=(
    183829460855609442
    3156155872654629090
    3461811179177118163
    4058410353286511411
    5200186706748209867
    6104545334635651714
    16345319168590318167
)

model_ls=(
    VGGT
)

conf_threshold_ls=(
    75
)

for scene in "${scene_ls[@]}"; do
    for conf_threshold in "${conf_threshold_ls[@]}"; do
        for model in "${model_ls[@]}"; do
            echo "------------ ${scene} ${model} ${conf_threshold}"

            data_folder="${data_root}/${scene}"
            image_dir="${data_folder}/image"
            scene_run_dir="${run_root}/${scene}"
            mkdir -p "${scene_run_dir}"

            # Step 1: run 5-view reconstruction and write FRONT trajectory.
            python vggt-long-multiview.py \
                --image_dir "${image_dir}" \
                --config configs/multiview-waymo.yaml \
                --camera_order "${camera_order}" \
                --loop_camera "${front_camera}" \
                --traj_camera "${front_camera}" \
                --save_dir "${scene_run_dir}" # add --disable_sky_mask here to skip sky masking

            # Step 2: export to TALO format.
            # Use all-view poses for camera indexing, then export only FRONT for trajectory eval.
            python scripts/export_TALO.py \
                --input_dir "${scene_run_dir}" \
                --output_dir "${scene_run_dir}" \
                --camera_order "${camera_order}" \
                --front_camera "${front_camera}" \
                --poses_name camera_poses_all_views.txt

            # Step 3: run evaluation.
            python scripts/eval_vis_pcd_traj.py \
                --GT "${data_folder}" \
                --pred "${scene_run_dir}" \
                --eval_pcd \
                --eval_traj
        done
    done
done
