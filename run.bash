#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

dataset="waymo"
data_root="data/${dataset}"
output_root="exps/waymo-multiview"
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
run_root="${output_root}/${run_time}"
config_path="configs/multiview-waymo.yaml"

scene_ls=(
    # 183829460855609442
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
            # Original sequential runner:
            # python vggt-long-multiview.py \
            #     --image_dir "${image_dir}" \
            #     --config "${config_path}" \
            #     --save_dir "${scene_run_dir}" # add --disable_sky_mask here to skip sky masking
            python vggt-long-multiview-parallel.py \
                --image_dir "${image_dir}" \
                --config "${config_path}" \
                --save_dir "${scene_run_dir}" # add --disable_sky_mask here to skip sky masking

            # Step 2a: evaluate the sequential Sim3-only baseline.
            python eval/eval_waymo.py \
                --GT "${data_folder}" \
                --pred "${scene_run_dir}/_alignment_variants/sim3" \
                --report_dir "${scene_run_dir}/sim3" \
                --config "${config_path}" \
                --eval_pcd \
                --eval_traj

            # Step 2b: evaluate the final Sim3 + rig-aware reconstruction.
            python eval/eval_waymo.py \
                --GT "${data_folder}" \
                --pred "${scene_run_dir}" \
                --report_dir "${scene_run_dir}/sim3+rig_aware" \
                --config "${config_path}" \
                --eval_pcd \
                --eval_traj

            #DO NOT REMOVE THE FOLLOWING COMMENTED OUT BLOCKS. They are useful for cross-checking and visualization.

            # Optional cross-check: export to TALO format, then run the TALO-style eval.
            # This should produce the same metrics as eval/eval_waymo.py when both use
            # the same GT cache, point cloud, trajectory camera, and alignment settings.
            #
            # python scripts/export_TALO.py \
            #     --input_dir "${scene_run_dir}" \
            #     --output_dir "${scene_run_dir}" \
            #     --config "${config_path}" \
            #     --poses_name camera_poses_all_views.txt
            #
            # python scripts/eval_vis_pcd_traj.py \
            #     --GT "${data_folder}" \
            #     --pred "${scene_run_dir}" \
            #     --eval_pcd \
            #     --eval_traj

            # Step 4: Visualize result.
            # Keep --cameras in sync with Model.camera_order in "${config_path}".
            python vis/vis_waymo.py \
                --gt "${data_folder}" \
                --pred "${scene_run_dir}" \
                --cameras "FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT" \
                --pov-camera "FRONT" \
                --pointcloud pred \
                --pred-point-source combined_ply

        done
    done
done
