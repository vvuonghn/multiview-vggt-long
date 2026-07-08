#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo "Usage: $0 <method_name> [scene_id] [config_path]"
    echo "Example: $0 robust-rig"
    echo "Example: $0 dynamic-mask 3461811179177118163 configs/multiview-waymo.yaml"
    exit 1
fi

method_name="$1"
scene_id="${2:-3461811179177118163}"
config_path="${3:-configs/multiview-waymo.yaml}"

camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
front_camera="FRONT"
data_root="data/waymo"
output_root="exps/waymo-multiview/improve/${method_name}"
scene_dir="${data_root}/${scene_id}"
image_dir="${scene_dir}/image"
run_dir="${output_root}/${scene_id}"

if [[ ! -d "${scene_dir}" ]]; then
    echo "Scene directory not found: ${scene_dir}"
    exit 1
fi

mkdir -p "${run_dir}"

echo "============================================================"
echo "Method     : improve/${method_name}"
echo "Scene      : ${scene_id}"
echo "Config     : ${config_path}"
echo "Image dir  : ${image_dir}"
echo "Output dir : ${run_dir}"
echo "============================================================"

python vggt-long-multiview.py \
    --image_dir "${image_dir}" \
    --config "${config_path}" \
    --camera_order "${camera_order}" \
    --loop_camera "${front_camera}" \
    --traj_camera "${front_camera}" \
    --save_dir "${run_dir}"

python scripts/export_TALO.py \
    --input_dir "${run_dir}" \
    --output_dir "${run_dir}" \
    --camera_order "${camera_order}" \
    --front_camera "${front_camera}" \
    --poses_name camera_poses_all_views.txt

python scripts/eval_pcd_traj.py \
    --GT "${scene_dir}" \
    --pred "${run_dir}" \
    --eval_pcd \
    --eval_traj \
    --camera_order "${camera_order}" \
    --front_camera "${front_camera}" \
    --poses_name camera_poses_all_views.txt

echo "Done. Metrics should be available under:"
echo "  ${run_dir}"
