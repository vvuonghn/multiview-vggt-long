#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CONFIG="${CONFIG:-configs/one-stage-strict-waymo-best.yaml}"
DATA_ROOT="${DATA_ROOT:-data/waymo}"
FROZEN_ROOT="${FROZEN_ROOT:-data/waymo-frozen-vggt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-exps/waymo-multiview/strict-one-stage-best/VGGT}"
CAMERA_ORDER="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"

DEFAULT_SCENES=(
  16345319168590318167
  183829460855609442
  3156155872654629090
  3461811179177118163
  4058410353286511411
  5200186706748209867
  6104545334635651714
)
if [[ -n "${SCENE:-}" ]]; then
  RUN_SCENES=("${SCENE}")
elif [[ -n "${SCENES:-}" ]]; then
  read -r -a RUN_SCENES <<< "${SCENES}"
else
  RUN_SCENES=("${DEFAULT_SCENES[@]}")
fi

mkdir -p "${OUTPUT_ROOT}"
for scene in "${RUN_SCENES[@]}"; do
  source_dir="${FROZEN_ROOT}/${scene}"
  data_dir="${DATA_ROOT}/${scene}"
  output_dir="${OUTPUT_ROOT}/${scene}"
  mkdir -p "${output_dir}"

  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" \
    scripts/replay_frozen_rig_aware.py \
    --source "${source_dir}" \
    --data "${data_dir}" \
    --output "${output_dir}" \
    --config "${CONFIG}" \
    --camera-order "${CAMERA_ORDER}" \
    --traj-camera FRONT \
    --materialize-checkpoint chunk_wise

  "${PYTHON_BIN}" eval/eval_waymo.py \
    --GT "${data_dir}" \
    --pred "${output_dir}/chunk_wise" \
    --report_dir "${output_dir}" \
    --config "${CONFIG}" \
    --camera_order "${CAMERA_ORDER}" \
    --traj_camera FRONT \
    --eval_pcd --eval_traj --eval_all_cameras \
    --metrics_name eval_metrics.json \
    --eval_traj_plot_path "${output_dir}/eval_traj.png" \
    --eval_traj_ply_path "${output_dir}/eval_traj.ply"

  "${PYTHON_BIN}" scripts/prune_to_eval_json.py "${output_dir}" \
    --metrics-name eval_metrics.json
done

if [[ ${#RUN_SCENES[@]} -gt 1 ]]; then
  "${PYTHON_BIN}" scripts/summarize_eval_metrics.py \
    "${OUTPUT_ROOT}" --trajectory-camera FRONT \
    --metrics-name eval_metrics.json --output-name summary.json
fi
