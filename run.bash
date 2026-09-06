#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

dataset="waymo"
data_root="data/${dataset}"
output_root="exps/waymo-multiview"
run_time="$(date '+%Y-%m-%d-%H-%M-%S')"
run_root="${output_root}/${run_time}"
# Re-fusion needs the raw per-frame point maps after reconstruction.
config_path="configs/multiview-waymo-refusion.yaml"
camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
traj_camera="FRONT"
rotation_refinement_name="visual-consensus-0.50"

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

# Motion visualization is image-only post-processing. It does not feed motion
# artifacts back into reconstruction, alignment, or evaluation.
motion_camera="FRONT"
motion_max_width=640
motion_workers="$(nproc)"
motion_opencv_threads_per_worker=1
motion_video_frame_step=2
motion_video_fps=15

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

            # Step 3: refine frame-to-frame rotations using independent visual
            # measurements from all synchronized cameras. This is the selected
            # RRE winner; it does not read GT poses or lidar during refinement.
            refinement_dir="${scene_run_dir}/${rotation_refinement_name}"
            python scripts/refine_multicam_rotation.py \
                --source "${scene_run_dir}" \
                --output "${refinement_dir}" \
                --mode visual \
                --image-root "${image_dir}" \
                --intrinsic-root "${data_folder}/intrinsic" \
                --camera-order "${camera_order}" \
                --consensus-strength 0.50

            python eval/eval_waymo.py \
                --GT "${data_folder}" \
                --pred "${refinement_dir}" \
                --report_dir "${refinement_dir}" \
                --config "${config_path}" \
                --camera_order "${camera_order}" \
                --traj_camera "${traj_camera}" \
                --eval_pcd \
                --eval_traj

            # Step 3b: make geometry consistent with the refined rotations by
            # transforming each raw per-frame point map with its camera-pose
            # correction, then filtering and merging the point maps again.
            refusion_dir="${scene_run_dir}/${rotation_refinement_name}-refused"
            python scripts/refuse_pointcloud_with_refined_poses.py \
                --source "${scene_run_dir}" \
                --refined "${refinement_dir}" \
                --output "${refusion_dir}" \
                --config "${config_path}" \
                --camera-order "${camera_order}"

            cp \
                "${refinement_dir}/camera_poses.txt" \
                "${refinement_dir}/camera_poses_all_views.txt" \
                "${refinement_dir}/intrinsic.txt" \
                "${refinement_dir}/intrinsic_all_views.txt" \
                "${refusion_dir}/"

            python eval/eval_waymo.py \
                --GT "${data_folder}" \
                --pred "${refusion_dir}" \
                --report_dir "${refusion_dir}" \
                --config "${config_path}" \
                --camera_order "${camera_order}" \
                --traj_camera "${traj_camera}" \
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
                --pred "${refusion_dir}" \
                --cameras "FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT" \
                --pov-camera "FRONT" \
                --pointcloud pred \
                --pred-point-source combined_ply

            # Step 5: estimate and visualize motion without changing results.
            motion_dir="${scene_run_dir}/motion"
            motion_csv="${motion_dir}/motion.csv"
            mkdir -p "${motion_dir}"

            python utils/motion.py \
                --image_dir "${image_dir}/${motion_camera}" \
                --max_width "${motion_max_width}" \
                --workers "${motion_workers}" \
                --opencv_threads_per_worker "${motion_opencv_threads_per_worker}" \
                --output "${motion_dir}/motion.png" \
                --csv "${motion_csv}" \
                2>&1 | tee "${motion_dir}/motion.log"

            python scripts/visualize_kitti_motion_loop_causal.py \
                --image_dir "${image_dir}/${motion_camera}" \
                --motion_csv "${motion_csv}" \
                --poses "${data_folder}/cam2world/${motion_camera}" \
                --kept_loops "${scene_run_dir}/loop_closures.txt" \
                --rejected_loops "${motion_dir}/loop_closures_motion_rejected_stop.txt" \
                --output "${motion_dir}/causal_motion_loop.mp4" \
                --preview "${motion_dir}/causal_motion_loop_preview.png" \
                --frame_step "${motion_video_frame_step}" \
                --fps "${motion_video_fps}" \
                2>&1 | tee "${motion_dir}/causal_motion_loop.log"

        done
    done
done
