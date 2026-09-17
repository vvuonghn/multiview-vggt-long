#!/usr/bin/env bash
set -euo pipefail

# Evaluate the same camera-frame lambda=0.50 ablation independently on all
# four backbones. Each completed sample is reduced to eval_metrics.json.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"
output_root="${NUSCENES_OUTPUT_ROOT:-${repo_root}/exps/nuscenes-multiview/camera-frame-0.50-all-models}"
config="${CONFIG:-configs/tuning/joint-visual-nuscenes-vggt-omega-camera-frame-0p50.yaml}"
camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"
traj_camera="CAM_FRONT"

# Preserve the requested execution order. Override with MODELS if needed.
read -r -a models <<< "${MODELS:-Map Pi3 VGGT-Omega VGGT}"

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

assert_safe_scene_dir() {
    local scene_dir="$1"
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
    assert_safe_scene_dir "${scene_dir}"
    if [[ -d "${scene_dir}" && ! -f "${scene_dir}/eval_metrics.json" ]]; then
        echo "CLEAR incomplete ${scene_dir}"
        find "${scene_dir}" -mindepth 1 -depth -delete
    fi
}

keep_metrics_only() {
    local scene_dir="$1"
    local metrics="${scene_dir}/eval_metrics.json"
    assert_safe_scene_dir "${scene_dir}"
    validate_metrics "${metrics}"
    find "${scene_dir}" -mindepth 1 -depth ! -path "${metrics}" -delete
    echo "KEPT ${metrics}"
}

[[ -x "${python_bin}" ]] || { echo "Python is not executable: ${python_bin}" >&2; exit 1; }
[[ -d "${data_root}" ]] || { echo "Missing NuScenes root: ${data_root}" >&2; exit 1; }
[[ -f "${config}" ]] || { echo "Missing config: ${config}" >&2; exit 1; }

if [[ -n "${NUSCENES_SCENES:-}" ]]; then
    read -r -a scenes <<< "${NUSCENES_SCENES}"
else
    mapfile -t scenes < <(
        find "${data_root}" -mindepth 1 -maxdepth 1 -type d -name 'scene-*' -printf '%f\n' | sort
    )
fi
(( ${#scenes[@]} > 0 )) || { echo "No NuScenes scenes found" >&2; exit 1; }

mkdir -p "${output_root}"
echo "NuScenes scenes: ${scenes[*]}"
echo "Models: ${models[*]}"
echo "Shared config: ${config}"

for model in "${models[@]}"; do
    case "${model}" in
        Map|Pi3|VGGT-Omega|VGGT) ;;
        *) echo "Unsupported model: ${model}" >&2; exit 2 ;;
    esac

    for scene in "${scenes[@]}"; do
        data_dir="${data_root}/${scene}"
        scene_dir="${output_root}/${model}/${scene}"
        metrics="${scene_dir}/eval_metrics.json"

        [[ -d "${data_dir}/image" ]] || { echo "Missing image directory: ${data_dir}/image" >&2; exit 1; }
        if [[ -f "${metrics}" ]]; then
            keep_metrics_only "${scene_dir}"
            echo "SKIP NuScenes/${model}/${scene}"
            continue
        fi

        clear_incomplete_scene "${scene_dir}"
        mkdir -p "${scene_dir}"
        echo "RUN NuScenes/${model}/${scene} config=${config}"

        CUDA_VISIBLE_DEVICES="${gpu_ids}" "${python_bin}" \
            vggt-long-multiview-parallel.py \
            --image_dir "${data_dir}/image" \
            --config "${config}" \
            --model "${model}" \
            --camera_order "${camera_order}" \
            --loop_camera "${traj_camera}" \
            --traj_camera "${traj_camera}" \
            --save_dir "${scene_dir}"

        "${python_bin}" eval/eval_waymo.py \
            --GT "${data_dir}" \
            --pred "${scene_dir}" \
            --report_dir "${scene_dir}" \
            --config "${config}" \
            --camera_order "${camera_order}" \
            --traj_camera "${traj_camera}" \
            --gt_cameras "${camera_order}" \
            --eval_pcd \
            --eval_traj

        keep_metrics_only "${scene_dir}"
    done
done

echo "DONE. Outputs contain only eval_metrics.json under ${output_root}/MODEL/SCENE."
