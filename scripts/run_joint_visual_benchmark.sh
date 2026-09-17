#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
keep_metrics_only="${KEEP_METRICS_ONLY:-0}"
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

if [[ "${keep_metrics_only}" != "0" && "${keep_metrics_only}" != "1" ]]; then
    echo "KEEP_METRICS_ONLY must be 0 or 1" >&2
    exit 2
fi

validate_metrics() {
    "${python_bin}" - "$1" <<'PY'
import json
import math
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    metrics = json.load(handle)

for group, key in (
    ("trajectory", "ATE_RMSE"),
    ("trajectory", "RTE_RMSE"),
    ("trajectory", "RRE_RMSE"),
    ("pcd_after_icp", "acc"),
    ("pcd_after_icp", "comp"),
    ("pcd_after_icp", "chamfer"),
):
    value = metrics[group][key]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid metric {group}.{key}: {value!r}")
PY
}

prune_scene_artifacts() {
    local scene_dir="$1"
    local metrics="${scene_dir}/eval_metrics.json"
    local sim3_metrics="${scene_dir}/sim3_eval_metrics.json"
    local resolved_scene resolved_root
    resolved_scene="$(realpath -m "${scene_dir}")"
    resolved_root="$(realpath -m "${output_root}")"
    [[ "${resolved_scene}" == "${resolved_root}/"* && "${resolved_scene}" != "${resolved_root}" ]] || {
        echo "Refusing unsafe cleanup path: ${resolved_scene}" >&2
        exit 1
    }
    validate_metrics "${sim3_metrics}"
    validate_metrics "${metrics}"
    find "${scene_dir}" -mindepth 1 -depth \
        ! -path "${sim3_metrics}" \
        ! -path "${metrics}" \
        -delete
    echo "KEPT only ${sim3_metrics} and ${metrics}"
}

for scene in "$@"; do
    data_dir="${data_root}/${scene}"
    output_dir="${output_root}/${scene}"
    if [[ -f "${output_dir}/sim3_eval_metrics.json" && -f "${output_dir}/eval_metrics.json" ]]; then
        if [[ "${keep_metrics_only}" == "1" ]]; then
            prune_scene_artifacts "${output_dir}"
        fi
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
        --eval_all_cameras
    )
    if [[ "${dataset}" == "nuscenes" ]]; then
        eval_args+=(--gt_cameras "${camera_order}")
    fi
    "${python_bin}" eval/eval_waymo.py \
        "${eval_args[@]}" \
        --pred "${output_dir}/_alignment_variants/sim3" \
        --metrics_name sim3_eval_metrics.json
    "${python_bin}" eval/eval_waymo.py "${eval_args[@]}"
    if [[ "${keep_metrics_only}" == "1" ]]; then
        prune_scene_artifacts "${output_dir}"
    fi
done
