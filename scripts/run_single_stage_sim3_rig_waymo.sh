#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

scene="${1:-3461811179177118163}"
python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
data_root="${DATA_ROOT:-${repo_root}/data/waymo}"
report_root="${REPORT_ROOT:-/home/dal812658/work/code/multiview-vggt-long/exps/waymo-multiview/single-stage-sim3-rig}"
config="${CONFIG:-configs/single-stage-waymo.yaml}"
output_dir="${report_root}/${scene}"
log_path="${report_root}/${scene}.log"
camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"

[[ -x "${python_bin}" ]] || {
    echo "Python is not executable: ${python_bin}" >&2
    exit 1
}
[[ -f "${config}" ]] || {
    echo "Missing config: ${config}" >&2
    exit 1
}
[[ -d "${data_root}/${scene}/image" ]] || {
    echo "Missing Waymo images: ${data_root}/${scene}/image" >&2
    exit 1
}

mkdir -p "${report_root}"

# This branch implements the experimental early single-stage path in the
# non-parallel runner. Validate imports before starting the expensive job.
"${python_bin}" -m py_compile \
    rig_aware/optimizer.py \
    rig_aware/data.py \
    vggt-long-multiview.py

if [[ ! -f "${output_dir}/camera_poses_all_views.txt" ]]; then
    if [[ -e "${output_dir}" ]]; then
        unexpected_entry="$(
            find "${output_dir}" -mindepth 1 -maxdepth 1 \
                ! -name "$(basename "${config}")" -print -quit
        )"
        if [[ -n "${unexpected_entry}" ]]; then
            echo "Incomplete output already exists: ${output_dir}" >&2
            echo "Move it aside before retrying." >&2
            exit 1
        fi
        echo "Continuing from config-only output directory: ${output_dir}"
    fi

    set -o pipefail
    CUDA_VISIBLE_DEVICES="${gpu_ids}" "${python_bin}" vggt-long-multiview.py \
        --image_dir "${data_root}/${scene}/image" \
        --config "${config}" \
        --camera_order "${camera_order}" \
        --loop_camera FRONT \
        --traj_camera FRONT \
        --save_dir "${output_dir}" \
        2>&1 | tee "${log_path}"
else
    echo "Reusing reconstruction: ${output_dir}"
fi

if [[ ! -f "${output_dir}/eval_metrics.json" ]]; then
    "${python_bin}" eval/eval_waymo.py \
        --GT "${data_root}/${scene}" \
        --pred "${output_dir}" \
        --report_dir "${output_dir}" \
        --config "${config}" \
        --camera_order "${camera_order}" \
        --traj_camera FRONT \
        --eval_pcd --eval_traj --eval_all_cameras
else
    echo "Reusing evaluation: ${output_dir}/eval_metrics.json"
fi

echo "Run output: ${output_dir}"
echo "Metrics: ${output_dir}/eval_metrics.json"
echo "Log: ${log_path}"
