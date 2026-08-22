#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

data_root="data/nuscenes"
output_root="exps/nuscenes-multiview"
run_time="${RUN_TIME:-$(date '+%Y-%m-%d-%H-%M-%S')}"
run_root="${output_root}/${run_time}"
config_path="configs/multiview-nuscenes.yaml"
camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"

default_scenes=(
    scene-0003
    scene-0012
    scene-0013
    scene-0036
    scene-0039
    scene-0092
    scene-0094
)

# Optional positional arguments limit the run to selected scenes.
if (($# > 0)); then
    scene_ls=("$@")
else
    scene_ls=("${default_scenes[@]}")
fi

for scene in "${scene_ls[@]}"; do
    data_folder="${data_root}/${scene}"
    image_dir="${data_folder}/image"
    scene_run_dir="${run_root}/${scene}"

    if [[ ! -d "${image_dir}" ]]; then
        echo "Missing nuScenes image directory: ${image_dir}" >&2
        exit 1
    fi
    if [[ ! -f "${data_folder}/GT_points.npz" ]]; then
        echo "Missing nuScenes GT cache: ${data_folder}/GT_points.npz" >&2
        exit 1
    fi

    mkdir -p "${scene_run_dir}"
    echo "------------ ${scene} reconstruction"

    # Step 1: six-view reconstruction with CAM_FRONT as loop/trajectory camera.
    python vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config_path}" \
        --save_dir "${scene_run_dir}"

    # Step 2a: sequential Sim3-only baseline.
    python eval/eval_waymo.py \
        --GT "${data_folder}" \
        --pred "${scene_run_dir}/_alignment_variants/sim3" \
        --report_dir "${scene_run_dir}/sim3" \
        --config "${config_path}" \
        --gt_cameras "${camera_order}" \
        --eval_pcd \
        --eval_traj

    # Step 2b: final Sim3 + rig-aware reconstruction.
    python eval/eval_waymo.py \
        --GT "${data_folder}" \
        --pred "${scene_run_dir}" \
        --report_dir "${scene_run_dir}/sim3+rig_aware" \
        --config "${config_path}" \
        --gt_cameras "${camera_order}" \
        --eval_pcd \
        --eval_traj
done

echo "nuScenes reconstruction and evaluation complete: ${run_root}"
