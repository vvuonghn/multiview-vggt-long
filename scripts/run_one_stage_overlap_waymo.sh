#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
SCENE="${SCENE:-3461811179177118163}"
CONFIG="${CONFIG:-configs/one-stage-overlap-final.yaml}"
DATA_ROOT="${DATA_ROOT:-data/waymo}"
OUTPUT_ROOT="${OUTPUT_ROOT:-exps/waymo-multiview/improve-rre/one-stage-overlap}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${SCENE}}"
CAMERA_ORDER="${CAMERA_ORDER:-FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT}"
TRAJ_CAMERA="${TRAJ_CAMERA:-FRONT}"
LOOP_CAMERA="${LOOP_CAMERA:-FRONT}"
CHUNK_BATCH_SIZE="${CHUNK_BATCH_SIZE:-1}"
SKIP_RECONSTRUCTION="${SKIP_RECONSTRUCTION:-0}"
SKIP_EVALUATION="${SKIP_EVALUATION:-0}"

IMAGE_DIR="${DATA_ROOT}/${SCENE}/image"
GT_DIR="${DATA_ROOT}/${SCENE}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -d "${IMAGE_DIR}" ]]; then
  echo "Waymo image directory not found: ${IMAGE_DIR}" >&2
  exit 1
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "Config not found: ${CONFIG}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

echo "[one-stage] scene=${SCENE}"
echo "[one-stage] config=${CONFIG}"
echo "[one-stage] output=${OUTPUT_DIR}"

if [[ "${SKIP_RECONSTRUCTION}" != "1" ]]; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" \
    vggt-long-multiview-parallel.py \
    --image_dir "${IMAGE_DIR}" \
    --config "${CONFIG}" \
    --camera_order "${CAMERA_ORDER}" \
    --loop_camera "${LOOP_CAMERA}" \
    --traj_camera "${TRAJ_CAMERA}" \
    --chunk_batch_size "${CHUNK_BATCH_SIZE}" \
    --save_dir "${OUTPUT_DIR}"
fi

if [[ "${SKIP_EVALUATION}" != "1" ]]; then
  "${PYTHON_BIN}" eval/eval_waymo.py \
    --GT "${GT_DIR}" \
    --pred "${OUTPUT_DIR}" \
    --report_dir "${OUTPUT_DIR}" \
    --config "${CONFIG}" \
    --camera_order "${CAMERA_ORDER}" \
    --traj_camera "${TRAJ_CAMERA}" \
    --eval_pcd \
    --eval_traj \
    --eval_all_cameras
fi

if [[ -f "${OUTPUT_DIR}/eval_metrics.json" ]]; then
  echo "[one-stage] metrics=${OUTPUT_DIR}/eval_metrics.json"
else
  echo "[one-stage] finished without eval_metrics.json" >&2
fi
