#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run_single.sh DATASET SCENE [MODEL]

DATASET  waymo or nuscenes
SCENE    Waymo segment ID or NuScenes scene name
MODEL    VGGT, VGGT-Omega, Pi3, or Map (default: VGGT)

Environment overrides:
  PYTHON_BIN, CUDA_VISIBLE_DEVICES, DATA_ROOT, OUTPUT_ROOT,
  RUN_OUTPUT_DIR, POSE_OUTPUT_ROOT, CONFIG, PREFLIGHT_ONLY,
  CHUNK_BATCH_SIZE, JSON_ONLY, EVAL_SIM3_BASELINE
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
[[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }

dataset="$1"
scene="$2"
model="${3:-VGGT}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
pose_output_root="${POSE_OUTPUT_ROOT:-${repo_root}/tools/campose/Pose}"

case "${dataset}" in
    waymo)
        default_data_root="${repo_root}/data/waymo"
        camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
        traj_camera="FRONT"
        config_prefix="waymo"
        ;;
    nuscenes)
        default_data_root="${repo_root}/data/nuscenes"
        camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"
        traj_camera="CAM_FRONT"
        config_prefix="nuscenes"
        ;;
    *) echo "Unsupported dataset: ${dataset}" >&2; usage >&2; exit 2 ;;
esac

case "${model}" in
    VGGT) config_suffix="pose-refusion.yaml" ;;
    VGGT-Omega) config_suffix="vggt-omega-pose-refusion.yaml" ;;
    Pi3) config_suffix="pi3-pose-refusion.yaml" ;;
    Map) config_suffix="map-pose-refusion.yaml" ;;
    *) echo "Unsupported model: ${model}" >&2; exit 2 ;;
esac

data_root="${DATA_ROOT:-${default_data_root}}"
output_root="${OUTPUT_ROOT:-${repo_root}/exps/${dataset}-multiview/runs}"
output_dir="${RUN_OUTPUT_DIR:-${output_root}/${model}/${scene}}"
if [[ -n "${CONFIG:-}" ]]; then
    config="${CONFIG}"
elif [[ "${dataset}" == "waymo" && "${model}" == "VGGT" ]]; then
    # Waymo/VGGT uses the coupled streaming solver: chunk Sim(3), body poses
    # and the shared rig are optimized by one objective per overlap window.
    config="configs/one-stage-overlap-final.yaml"
else
    config="configs/tuning/joint-visual-${config_prefix}-${config_suffix}"
fi
data_dir="${data_root}/${scene}"
image_dir="${data_dir}/image"
pose_dir="${pose_output_root}/${dataset}/${scene}/${model}"

command -v "${python_bin}" >/dev/null 2>&1 || {
    echo "Python is not executable or not on PATH: ${python_bin}" >&2
    exit 1
}
[[ -f "${config}" ]] || { echo "Missing config: ${config}" >&2; exit 1; }
[[ -d "${image_dir}" ]] || { echo "Missing image directory: ${image_dir}" >&2; exit 1; }

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "PRECHECK ${dataset}/${model}/${scene}"
    echo "Data: ${data_dir}"
    echo "Config: ${config}"
    echo "Output: ${output_dir}"
    exit 0
fi

# A pruned JSON-only run is complete even though its reconstruction artifacts
# have intentionally been removed. This makes full benchmarks safely resumable
# without rebuilding scenes that already produced valid metrics.
if [[ "${JSON_ONLY:-0}" == "1" && -f "${output_dir}/eval_metrics.json" ]]; then
    echo "Reusing JSON-only evaluation: ${output_dir}/eval_metrics.json"
    exit 0
fi

if [[ ! -f "${output_dir}/camera_poses_all_views.txt" ]]; then
    if [[ -e "${output_dir}" ]]; then
        echo "Incomplete output exists at ${output_dir}. Move it aside before retrying." >&2
        exit 1
    fi
    mkdir -p "${output_dir}"
    CUDA_VISIBLE_DEVICES="${gpu_ids}" "${python_bin}" \
        vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config}" \
        --chunk_batch_size "${CHUNK_BATCH_SIZE:-1}" \
        --camera_order "${camera_order}" \
        --loop_camera "${traj_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${output_dir}"
else
    echo "Reusing reconstruction: ${output_dir}"
fi

eval_args=(
    --GT "${data_dir}"
    --pred "${output_dir}"
    --report_dir "${output_dir}"
    --config "${config}"
    --camera_order "${camera_order}"
    --traj_camera "${traj_camera}"
    --eval_pcd --eval_traj --eval_all_cameras
)
[[ "${dataset}" == "nuscenes" ]] && eval_args+=(--gt_cameras "${camera_order}")

if [[ ! -f "${output_dir}/eval_metrics.json" ]]; then
    sim3_dir="${output_dir}/_alignment_variants/sim3"
    if [[ "${EVAL_SIM3_BASELINE:-0}" == "1" && -d "${sim3_dir}" ]]; then
        "${python_bin}" eval/eval_waymo.py "${eval_args[@]}" \
            --pred "${sim3_dir}" --metrics_name sim3_eval_metrics.json
    fi
    "${python_bin}" eval/eval_waymo.py "${eval_args[@]}"
else
    echo "Reusing evaluation: ${output_dir}/eval_metrics.json"
fi

for required in camera_poses_all_views.txt intrinsic_all_views.txt eval_metrics.json; do
    [[ -f "${output_dir}/${required}" ]] || {
        echo "Missing expected output: ${output_dir}/${required}" >&2
        exit 1
    }
done
[[ -f "${output_dir}/pcd/combined_pcd.ply" ]] || {
    echo "Missing expected point cloud: ${output_dir}/pcd/combined_pcd.ply" >&2
    exit 1
}

if [[ "${JSON_ONLY:-0}" == "1" ]]; then
    prune_args=("${output_dir}" --metrics-name eval_metrics.json)
    if [[ -f "${output_dir}/sim3_eval_metrics.json" ]]; then
        prune_args+=(--metrics-name sim3_eval_metrics.json)
    fi
    "${python_bin}" scripts/prune_to_eval_json.py "${prune_args[@]}"
    echo "Metrics: ${output_dir}/eval_metrics.json"
    exit 0
fi

mkdir -p "${pose_dir}"
install -m 0644 "${output_dir}/camera_poses_all_views.txt" "${pose_dir}/camera_poses_all_views.txt"
install -m 0644 "${output_dir}/intrinsic_all_views.txt" "${pose_dir}/intrinsic_all_views.txt"
install -m 0644 "${output_dir}/eval_metrics.json" "${pose_dir}/eval.json"
if [[ -f tools/campose/export_pose_tree.py && -f tools/campose/plot_pose_tree_2d.py ]]; then
    "${python_bin}" tools/campose/export_pose_tree.py \
        --pose-path "${pose_dir}/camera_poses_all_views.txt" \
        --gt-dir "${data_dir}" --intrinsics-dir "${pose_dir}"
    "${python_bin}" tools/campose/plot_pose_tree_2d.py \
        --pose-path "${pose_dir}/camera_poses_all_views.txt" --gt-dir "${data_dir}"
    echo "Camera-pose PLY: ${pose_dir}/pose_vs_GT_mesh.ply"
    echo "Trajectory PNG: ${pose_dir}/trajectory_heatmap_2d.png"
else
    echo "Skipping optional camera-pose visualization: tools/campose scripts are unavailable"
fi

echo "Run output: ${output_dir}"
echo "Metrics: ${output_dir}/eval_metrics.json"
echo "Point cloud: ${output_dir}/pcd/combined_pcd.ply"
