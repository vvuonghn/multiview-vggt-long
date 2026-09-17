#!/usr/bin/env bash
set -euo pipefail

# Full independent-backbone evaluation. No prediction or pose is shared or
# fused between VGGT, VGGT-Omega, Pi3, and MapAnything.
#
# A completed sample is reduced to one validated eval_metrics.json to keep the
# experiment small. Incomplete samples are retained for diagnosis and cleared
# automatically when this script is resumed.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
waymo_data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"
waymo_output_root="${WAYMO_TUNE_ROOT:-${repo_root}/exps/waymo-multiview/tune-independent-top1}"
nuscenes_output_root="${NUSCENES_TUNE_ROOT:-${repo_root}/exps/nuscenes-multiview/tune-independent-top1}"

read -r -a models <<< "${MODELS:-Map Pi3 VGGT-Omega VGGT}"

waymo_camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
nuscenes_camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"

config_for() {
    local dataset="$1"
    local model="$2"
    case "${dataset}:${model}" in
        waymo:VGGT) echo "configs/tuning/joint-visual-waymo-camera-frame-refusion.yaml" ;;
        waymo:VGGT-Omega) echo "configs/tuning/joint-visual-waymo-vggt-omega-pose-refusion.yaml" ;;
        waymo:Pi3) echo "configs/tuning/joint-visual-waymo-pi3-pose-refusion.yaml" ;;
        waymo:Map) echo "configs/tuning/joint-visual-waymo-map-pose-refusion.yaml" ;;
        nuscenes:VGGT) echo "configs/tuning/joint-visual-nuscenes-camera-frame-refusion.yaml" ;;
        nuscenes:VGGT-Omega) echo "configs/tuning/joint-visual-nuscenes-vggt-omega-pose-refusion.yaml" ;;
        nuscenes:Pi3) echo "configs/tuning/joint-visual-nuscenes-pi3-pose-refusion.yaml" ;;
        nuscenes:Map) echo "configs/tuning/joint-visual-nuscenes-map-coverage-0p40.yaml" ;;
        *) echo "Unsupported dataset/model: ${dataset}/${model}" >&2; return 2 ;;
    esac
}

validate_metrics() {
    "${python_bin}" - "$1" <<'PY'
import json
import math
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    metrics = json.load(handle)

required = (
    ("trajectory", "ATE_RMSE"),
    ("trajectory", "RTE_RMSE"),
    ("trajectory", "RRE_RMSE"),
    ("pcd_after_icp", "acc"),
    ("pcd_after_icp", "comp"),
    ("pcd_after_icp", "chamfer"),
)
for group, key in required:
    value = metrics[group][key]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid metric {group}.{key}: {value!r}")
PY
}

assert_safe_scene_dir() {
    local scene_dir="$1"
    local output_root="$2"
    local resolved_scene resolved_root
    resolved_scene="$(realpath -m "${scene_dir}")"
    resolved_root="$(realpath -m "${output_root}")"
    [[ "${resolved_scene}" == "${resolved_root}/"* && "${resolved_scene}" != "${resolved_root}" ]] || {
        echo "Refusing unsafe output path: ${resolved_scene}" >&2
        exit 1
    }
}

clear_incomplete_scene() {
    local scene_dir="$1"
    local output_root="$2"
    assert_safe_scene_dir "${scene_dir}" "${output_root}"
    if [[ -d "${scene_dir}" && ! -f "${scene_dir}/eval_metrics.json" ]]; then
        echo "CLEAR incomplete ${scene_dir}"
        find "${scene_dir}" -mindepth 1 -depth -delete
    fi
}

keep_metrics_only() {
    local scene_dir="$1"
    local output_root="$2"
    local metrics="${scene_dir}/eval_metrics.json"
    assert_safe_scene_dir "${scene_dir}" "${output_root}"
    validate_metrics "${metrics}"
    find "${scene_dir}" -mindepth 1 -depth ! -path "${metrics}" -delete
    echo "KEPT ${metrics}"
}

run_scene() {
    local dataset="$1"
    local model="$2"
    local scene="$3"
    local config="$4"
    local data_root="$5"
    local output_root="$6"
    local camera_order="$7"
    local traj_camera="$8"
    local data_dir="${data_root}/${scene}"
    local image_dir="${data_root}/${scene}/image"
    local scene_dir="${output_root}/${model}/${scene}"
    local metrics="${scene_dir}/eval_metrics.json"

    [[ -d "${image_dir}" ]] || { echo "Missing image directory: ${image_dir}" >&2; exit 1; }
    if [[ -f "${metrics}" ]]; then
        keep_metrics_only "${scene_dir}" "${output_root}"
        echo "SKIP ${dataset}/${model}/${scene}"
        return
    fi

    clear_incomplete_scene "${scene_dir}" "${output_root}"
    mkdir -p "${scene_dir}"
    echo "RUN ${dataset}/${model}/${scene} config=${config}"

    CUDA_VISIBLE_DEVICES="${gpu_ids}" "${python_bin}" \
        vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config}" \
        --camera_order "${camera_order}" \
        --loop_camera "${traj_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${scene_dir}"

    eval_args=(
        --GT "${data_dir}"
        --pred "${scene_dir}"
        --report_dir "${scene_dir}"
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
    keep_metrics_only "${scene_dir}" "${output_root}"
}

[[ -x "${python_bin}" ]] || { echo "Python is not executable: ${python_bin}" >&2; exit 1; }
[[ -d "${waymo_data_root}" ]] || { echo "Missing Waymo root: ${waymo_data_root}" >&2; exit 1; }
[[ -d "${nuscenes_data_root}" ]] || { echo "Missing NuScenes root: ${nuscenes_data_root}" >&2; exit 1; }

for model in "${models[@]}"; do
    for dataset in waymo nuscenes; do
        config="$(config_for "${dataset}" "${model}")"
        [[ -f "${config}" ]] || { echo "Missing config: ${config}" >&2; exit 1; }
    done
done

if [[ -n "${WAYMO_SCENES:-}" ]]; then
    read -r -a waymo_scenes <<< "${WAYMO_SCENES}"
else
    mapfile -t waymo_scenes < <(
        find "${waymo_data_root}" -mindepth 1 -maxdepth 1 -type d -name '[0-9]*' -printf '%f\n' | sort
    )
fi
if [[ -n "${NUSCENES_SCENES:-}" ]]; then
    read -r -a nuscenes_scenes <<< "${NUSCENES_SCENES}"
else
    mapfile -t nuscenes_scenes < <(
        find "${nuscenes_data_root}" -mindepth 1 -maxdepth 1 -type d -name 'scene-*' -printf '%f\n' | sort
    )
fi
(( ${#waymo_scenes[@]} > 0 )) || { echo "No Waymo scenes found" >&2; exit 1; }
(( ${#nuscenes_scenes[@]} > 0 )) || { echo "No NuScenes scenes found" >&2; exit 1; }

mkdir -p "${waymo_output_root}" "${nuscenes_output_root}"

echo "Waymo scenes: ${waymo_scenes[*]}"
echo "NuScenes scenes: ${nuscenes_scenes[*]}"
echo "Models: ${models[*]}"

# Run the requested NuScenes batch first. Every model uses its own frozen
# config and never consumes another backbone's predictions.
for model in "${models[@]}"; do
    config="$(config_for nuscenes "${model}")"
    for scene in "${nuscenes_scenes[@]}"; do
        run_scene nuscenes "${model}" "${scene}" "${config}" \
            "${nuscenes_data_root}" "${nuscenes_output_root}" "${nuscenes_camera_order}" CAM_FRONT
    done
done

for model in "${models[@]}"; do
    config="$(config_for waymo "${model}")"
    for scene in "${waymo_scenes[@]}"; do
        run_scene waymo "${model}" "${scene}" "${config}" \
            "${waymo_data_root}" "${waymo_output_root}" "${waymo_camera_order}" FRONT
    done
done

echo "DONE. Per-sample outputs contain only eval_metrics.json."
echo "Waymo: ${waymo_output_root}"
echo "NuScenes: ${nuscenes_output_root}"
