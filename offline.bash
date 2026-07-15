#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

dataset="waymo"
data_root="data/${dataset}"
output_root="exps/waymo-multiview"
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
# run_root="${output_root}/${run_time}"
run_root="${output_root}/offline-opt"
config_path="configs/multiview-waymo-offline.yaml"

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
            timing_log="${scene_run_dir}/timings.log"
            : > "${timing_log}"

            # Step 1a: cache DINO/SALAD descriptors and regular VGGT chunk outputs.
            # Comment this command after build_features/loop_features/FRONT/<image_stem>.pt
            # and build_features/vggt/chunks/chunk_*.npy exist.
            step_start="$(date +%s)"
            python vggt-long-multiview-offline.py \
                --image_dir "${image_dir}" \
                --config "${config_path}" \
                --save_dir "${scene_run_dir}" \
                --build_features
            log_duration "build_features" "${step_start}" "${timing_log}"

            # # Step 1b: load cached descriptors/chunks, detect loops, run loop VGGT chunks, Sim3, Rig-aware, and write final outputs.
            # # Comment this command while generating only the feature/chunk cache.
            # step_start="$(date +%s)"
            # python vggt-long-multiview-offline.py \
            #     --image_dir "${image_dir}" \
            #     --config "${config_path}" \
            #     --save_dir "${scene_run_dir}" \
            #     --optimize # add --disable_sky_mask here to skip sky masking
            # log_duration "optimize" "${step_start}" "${timing_log}"

            # # Step 2: evaluate directly from combined_pcd.ply and camera_poses_all_views.txt.
            # # With both Step 1a and Step 1b run on the same scene_run_dir, this report
            # # should match run.bash for the same config, input data, and output directory.
            # step_start="$(date +%s)"
            # python eval/eval_waymo.py \
            #     --GT "${data_folder}" \
            #     --pred "${scene_run_dir}/optimize" \
            #     --config "${config_path}" \
            #     --eval_pcd \
            #     --eval_traj
            # log_duration "eval" "${step_start}" "${timing_log}"

            # #DO NOT REMOVE THE FOLLOWING COMMENTED OUT BLOCKS. They are useful for cross-checking and visualization.

            # # Optional cross-check: export to TALO format, then run the TALO-style eval.
            # # This should produce the same metrics as eval/eval_waymo.py when both use
            # # the same GT cache, point cloud, trajectory camera, and alignment settings.
            # #
            # # python scripts/export_TALO.py \
            # #     --input_dir "${scene_run_dir}/optimize" \
            # #     --output_dir "${scene_run_dir}/optimize" \
            # #     --config "${config_path}" \
            # #     --poses_name camera_poses_all_views.txt
            # #
            # # python scripts/eval_vis_pcd_traj.py \
            # #     --GT "${data_folder}" \
            # #     --pred "${scene_run_dir}/optimize" \
            # #     --eval_pcd \
            # #     --eval_traj

            # # Step 4: Visualize result.
            # # Keep --cameras in sync with Model.camera_order in "${config_path}".
            # step_start="$(date +%s)"
            # python vis/vis_waymo.py \
            #     --gt "${data_folder}" \
            #     --pred "${scene_run_dir}/optimize" \
            #     --cameras "FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT" \
            #     --pov-camera "FRONT" \
            #     --pointcloud pred \
            #     --pred-point-source combined_ply
            # log_duration "vis" "${step_start}" "${timing_log}"

        done
    done
done
