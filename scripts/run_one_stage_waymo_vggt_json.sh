#!/usr/bin/env bash
set -euo pipefail

# Full seven-scene Waymo/VGGT benchmark for the coupled overlap solver.
# Completed scenes are reused; newly completed scenes retain JSON metrics only.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
data_root="${WAYMO_DATA_ROOT:-data/waymo}"
output_root="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview/one-stage-json}"
config="${CONFIG:-configs/one-stage-overlap-final.yaml}"
scenes=(
  16345319168590318167
  183829460855609442
  3156155872654629090
  3461811179177118163
  4058410353286511411
  5200186706748209867
  6104545334635651714
)
if [[ -n "${SCENES:-}" ]]; then
  read -r -a scenes <<< "${SCENES}"
fi

for scene in "${scenes[@]}"; do
  output_dir="${output_root}/VGGT/${scene}"
  if [[ -f "${output_dir}/eval_metrics.json" && "${FORCE_RERUN:-0}" != "1" ]]; then
    echo "[one-stage-waymo-vggt] skip ${scene}"
    continue
  fi
  if [[ -e "${output_dir}" ]]; then
    if [[ "${RESTART_INCOMPLETE:-0}" != "1" && "${FORCE_RERUN:-0}" != "1" ]]; then
      echo "[one-stage-waymo-vggt] incomplete output: ${output_dir}" >&2
      echo "Rerun with RESTART_INCOMPLETE=1 to rebuild only this scene." >&2
      exit 1
    fi
    case "${output_dir}" in
      "${output_root}/VGGT"/*) ;;
      *) echo "Unsafe cleanup target: ${output_dir}" >&2; exit 1 ;;
    esac
    echo "[one-stage-waymo-vggt] remove previous scene ${scene}"
    find "${output_dir}" -depth -delete
  fi

  echo "[one-stage-waymo-vggt] run ${scene}"
  CUDA_VISIBLE_DEVICES="${gpu_ids}" \
  PYTHON_BIN="${python_bin}" \
  JSON_ONLY=1 \
  EVAL_SIM3_BASELINE=0 \
  DATA_ROOT="${data_root}" \
  OUTPUT_ROOT="${output_root}" \
  CONFIG="${config}" \
    bash run_single.sh waymo "${scene}" VGGT
done

"${python_bin}" scripts/summarize_eval_metrics.py "${output_root}/VGGT"
echo "[one-stage-waymo-vggt] summary=${output_root}/VGGT/summary.json"
