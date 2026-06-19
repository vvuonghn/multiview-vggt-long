#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

dataset="waymo"
data_root="data/${dataset}"
output_root="exps/waymo"
camera_order="FRONT_LEFT,FRONT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
front_camera="FRONT"

scene_ls=(
    183829460855609442
    # 3156155872654629090
    # 3461811179177118163
    # 4058410353286511411
    # 5200186706748209867
    # 6104545334635651714
    # 16345319168590318167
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
            save_root="${output_root}/${scene}"
            mkdir -p "${save_root}"

            # Step 1: run 5-view reconstruction and write FRONT trajectory.
            python vggt-long-multiview.py \
                --image_dir "${image_dir}" \
                --config configs/multiview-waymo.yaml \
                --camera_order "${camera_order}" \
                --loop_camera "${front_camera}" \
                --traj_camera "${front_camera}"

            generated_root="exps/${image_dir//\//_}"
            generated_run_dir=$(
                find "${generated_root}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' \
                    | sort -nr \
                    | head -n 1 \
                    | cut -d' ' -f2-
            )

            run_name="$(basename "${generated_run_dir}")"
            latest_run_dir="${save_root}/${run_name}"
            if [ "${generated_run_dir}" != "${latest_run_dir}" ]; then
                mv "${generated_run_dir}" "${latest_run_dir}"
            fi

            pred_dir="${save_root}/TALO/${model}+${conf_threshold}+our-${run_name}"

            # Step 2: export to TALO format.
            # Use all-view poses for camera indexing, then export only FRONT for trajectory eval.
            python scripts/export_TALO.py \
                --input_dir "${latest_run_dir}" \
                --output_dir "${pred_dir}" \
                --camera_order "${camera_order}" \
                --front_camera "${front_camera}" \
                --poses_name camera_poses_all_views.txt

            # Step 3: run evaluation.
            python scripts/eval_vis_pcd_traj.py \
                --GT "${data_folder}" \
                --pred "${pred_dir}" \
                --eval_pcd \
                --eval_traj
        done
    done
done
