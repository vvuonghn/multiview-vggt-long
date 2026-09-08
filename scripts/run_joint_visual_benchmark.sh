#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
dataset="${1:?usage: $0 DATASET CONFIG OUTPUT_ROOT SCENE...}"
config="${2:?missing config}"
output_root="${3:?missing output root}"
shift 3

if [[ "${dataset}" == "waymo" ]]; then
    data_root="${WAYMO_DATA_ROOT:-data/waymo}"
    camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
    traj_camera="FRONT"
elif [[ "${dataset}" == "nuscenes" ]]; then
    data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"
    camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"
    traj_camera="CAM_FRONT"
else
    echo "unsupported dataset: ${dataset}" >&2
    exit 2
fi

for scene in "$@"; do
    data_dir="${data_root}/${scene}"
    output_dir="${output_root}/${scene}"
    if [[ -f "${output_dir}/eval_metrics.json" ]]; then
        echo "SKIP complete ${dataset}/${scene}"
        continue
    fi
    mkdir -p "${output_dir}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${python_bin}" \
        vggt-long-multiview-parallel.py \
        --image_dir "${data_dir}/image" \
        --config "${config}" \
        --camera_order "${camera_order}" \
        --loop_camera "${traj_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${output_dir}"

    eval_args=(
        --GT "${data_dir}"
        --pred "${output_dir}"
        --report_dir "${output_dir}"
        --config "${config}"
        --camera_order "${camera_order}"
        --traj_camera "${traj_camera}"
        --eval_pcd
        --eval_traj
    )
    if [[ "${dataset}" == "nuscenes" ]]; then
        eval_args+=(--gt_cameras "${camera_order}")
    fi
    "${python_bin}" eval/eval_waymo.py "${eval_args[@]}"
done
