#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CONFIG="${CONFIG:-configs/tuning/joint-visual-waymo-post-rotation.yaml}"
DATA_ROOT="${DATA_ROOT:-data/waymo}"
# Keep immutable replay inputs outside exps so experiment cleanup cannot remove
# the raw chunks required by later pose-only ablations.
FROZEN_ROOT="${FROZEN_ROOT:-data/waymo-frozen-vggt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-exps/waymo-multiview/improve-rre/one-stage-final}"
CAMERA_ORDER="${CAMERA_ORDER:-FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT}"
TRAJ_CAMERA="${TRAJ_CAMERA:-FRONT}"
SKIP_OPTIMIZATION="${SKIP_OPTIMIZATION:-0}"
SKIP_EVALUATION="${SKIP_EVALUATION:-0}"
JSON_ONLY="${JSON_ONLY:-1}"

DEFAULT_SCENES=(
  16345319168590318167
  183829460855609442
  3156155872654629090
  3461811179177118163
  4058410353286511411
  5200186706748209867
  6104545334635651714
)

# With no environment override, run the complete seven-sequence Waymo set.
# SCENE keeps the convenient single-sequence mode; SCENES accepts a
# whitespace-separated subset.
if [[ -n "${SCENE:-}" ]]; then
  RUN_SCENES=("${SCENE}")
elif [[ -n "${SCENES:-}" ]]; then
  read -r -a RUN_SCENES <<< "${SCENES}"
else
  RUN_SCENES=("${DEFAULT_SCENES[@]}")
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "Config not found: ${CONFIG}" >&2
  exit 1
fi
if [[ -n "${FROZEN_SOURCE:-}" && ${#RUN_SCENES[@]} -ne 1 ]]; then
  echo "FROZEN_SOURCE can only be used with SCENE=<single sequence>" >&2
  exit 1
fi
if [[ -n "${OUTPUT_DIR:-}" && ${#RUN_SCENES[@]} -ne 1 ]]; then
  echo "OUTPUT_DIR can only be used with SCENE=<single sequence>" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"
echo "[one-stage-final] scenes=${RUN_SCENES[*]}"
echo "[one-stage-final] config=${CONFIG}"
echo "[one-stage-final] output_root=${OUTPUT_ROOT}"

for scene in "${RUN_SCENES[@]}"; do
  source_dir="${FROZEN_SOURCE:-${FROZEN_ROOT}/${scene}}"
  output_dir="${OUTPUT_DIR:-${OUTPUT_ROOT}/${scene}}"
  data_dir="${DATA_ROOT}/${scene}"

  if [[ ! -d "${source_dir}/_tmp_results_unaligned" ]]; then
    echo "Frozen raw chunk source not found: ${source_dir}" >&2
    exit 1
  fi
  if [[ ! -d "${data_dir}/image" ]]; then
    echo "Waymo scene not found: ${data_dir}" >&2
    exit 1
  fi

  mkdir -p "${output_dir}"
  echo "[one-stage-final] scene=${scene}"
  echo "[one-stage-final] frozen_source=${source_dir}"
  echo "[one-stage-final] output=${output_dir}"

  if [[ "${SKIP_OPTIMIZATION}" != "1" ]]; then
    initial_checkpoint="chunk_wise"
    if [[ "${SKIP_EVALUATION}" == "1" ]]; then
      initial_checkpoint="both"
    fi
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" \
      scripts/replay_frozen_rig_aware.py \
      --source "${source_dir}" \
      --data "${data_dir}" \
      --output "${output_dir}" \
      --config "${CONFIG}" \
      --camera-order "${CAMERA_ORDER}" \
      --traj-camera "${TRAJ_CAMERA}" \
      --materialize-checkpoint "${initial_checkpoint}"
  fi

  if [[ "${SKIP_EVALUATION}" != "1" ]]; then
    for checkpoint in chunk_wise full_opt; do
      if [[ "${checkpoint}" == "full_opt" && "${SKIP_OPTIMIZATION}" != "1" ]]; then
        CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" \
          scripts/replay_frozen_rig_aware.py \
          --source "${source_dir}" \
          --data "${data_dir}" \
          --output "${output_dir}" \
          --config "${CONFIG}" \
          --camera-order "${CAMERA_ORDER}" \
          --traj-camera "${TRAJ_CAMERA}" \
          --load-checkpoints \
          --materialize-checkpoint full_opt
      fi
      metrics_name="eval_metrics_${checkpoint}.json"
      "${PYTHON_BIN}" eval/eval_waymo.py \
        --GT "${data_dir}" \
        --pred "${output_dir}/${checkpoint}" \
        --report_dir "${output_dir}" \
        --config "${CONFIG}" \
        --camera_order "${CAMERA_ORDER}" \
        --traj_camera "${TRAJ_CAMERA}" \
        --eval_pcd \
        --eval_traj \
        --eval_all_cameras \
        --metrics_name "${metrics_name}" \
        --eval_traj_plot_path "${output_dir}/eval_traj_${checkpoint}.png" \
        --eval_traj_ply_path "${output_dir}/eval_traj_${checkpoint}.ply"
      if [[ "${JSON_ONLY}" == "1" ]]; then
        find "${output_dir}/${checkpoint}" -depth -delete
      fi
    done
  fi

  if [[ "${SKIP_EVALUATION}" != "1" ]]; then
    for metrics_name in eval_metrics_chunk_wise.json eval_metrics_full_opt.json; do
      if [[ ! -f "${output_dir}/${metrics_name}" ]]; then
        echo "Missing metrics: ${output_dir}/${metrics_name}" >&2
        exit 1
      fi
    done
  fi
  if [[ "${SKIP_EVALUATION}" != "1" && "${JSON_ONLY}" == "1" ]]; then
    "${PYTHON_BIN}" scripts/prune_to_eval_json.py "${output_dir}" \
      --metrics-name eval_metrics_chunk_wise.json \
      --metrics-name eval_metrics_full_opt.json
  fi
  echo "[one-stage-final] finished scene=${scene}"
done

if [[ "${SKIP_EVALUATION}" != "1" && ${#RUN_SCENES[@]} -gt 1 ]]; then
  "${PYTHON_BIN}" scripts/summarize_eval_metrics.py \
    "${OUTPUT_ROOT}" \
    --trajectory-camera "${TRAJ_CAMERA}" \
    --metrics-name eval_metrics_chunk_wise.json \
    --output-name summary_chunk_wise.json
  "${PYTHON_BIN}" scripts/summarize_eval_metrics.py \
    "${OUTPUT_ROOT}" \
    --trajectory-camera "${TRAJ_CAMERA}" \
    --metrics-name eval_metrics_full_opt.json \
    --output-name summary_full_opt.json
  echo "[one-stage-final] summaries=${OUTPUT_ROOT}/summary_{chunk_wise,full_opt}.json"
elif [[ "${SKIP_EVALUATION}" != "1" ]]; then
  echo "[one-stage-final] metrics=${output_dir}/eval_metrics_{chunk_wise,full_opt}.json"
fi
