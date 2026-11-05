#!/usr/bin/env bash
set -euo pipefail

# Run the fixed 7 Waymo + 7 NuScenes scenes with all four foundation models.
# Every combination uses overlap_one_stage; completed JSON results are safely
# resumable and reconstruction artifacts are pruned after evaluation.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
waymo_data_root="${WAYMO_DATA_ROOT:-data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-data/nuscenes}"
waymo_output_root="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview/strict-one-stage-full}"
nuscenes_output_root="${NUSCENES_OUTPUT_ROOT:-exps/nuscenes-multiview/strict-one-stage-full}"
read -r -a models <<< "${MODELS:-VGGT VGGT-Omega Pi3 Map}"

waymo_scenes=(
  16345319168590318167
  183829460855609442
  3156155872654629090
  3461811179177118163
  4058410353286511411
  5200186706748209867
  6104545334635651714
)
nuscenes_scenes=(
  scene-0003
  scene-0012
  scene-0013
  scene-0036
  scene-0039
  scene-0092
  scene-0094
)

config_for() {
  local dataset="$1"
  local model="$2"
  case "${dataset}:${model}" in
    # Use the selected strict one-stage export configuration: same coupled
    # optimizer, confidence filtering and Sim(3)-consistent point re-fusion.
    waymo:VGGT) echo "configs/one-stage-strict-waymo-best.yaml" ;;
    waymo:VGGT-Omega) echo "configs/tuning/one-stage-unisim-waymo-vggt-omega.yaml" ;;
    waymo:Pi3) echo "configs/tuning/one-stage-unisim-waymo-pi3.yaml" ;;
    waymo:Map) echo "configs/tuning/one-stage-unisim-waymo-map.yaml" ;;
    nuscenes:VGGT) echo "configs/tuning/one-stage-unisim-nuscenes-vggt.yaml" ;;
    nuscenes:VGGT-Omega) echo "configs/tuning/one-stage-unisim-nuscenes-vggt-omega.yaml" ;;
    nuscenes:Pi3) echo "configs/tuning/one-stage-unisim-nuscenes-pi3.yaml" ;;
    nuscenes:Map) echo "configs/tuning/one-stage-unisim-nuscenes-map.yaml" ;;
    *) echo "No UniSim one-stage config for ${dataset}/${model}" >&2; return 1 ;;
  esac
}

validate_strict_config() {
  local config="$1"
  "${python_bin}" - "${config}" <<'PY'
import sys
from loop_utils.config_utils import load_config

path = sys.argv[1]
cfg = load_config(path)["Model"]["rig_aware"]
if cfg.get("optimization_policy") != "overlap_one_stage":
    raise SystemExit(f"{path}: optimization_policy is not overlap_one_stage")
if cfg.get("overlap_use_pairwise_sim3_init", False):
    raise SystemExit(f"{path}: pairwise Sim(3) initialization must be disabled")
if float(cfg.get("lambda_pairwise_sim3", 0.0)) != 0.0:
    raise SystemExit(f"{path}: pairwise Sim(3) factor must be disabled")
if cfg.get("staged_optimization", False):
    raise SystemExit(f"{path}: staged_optimization must be disabled")
PY
}

run_dataset() {
  local dataset="$1"
  local data_root="$2"
  local output_root="$3"
  shift 3
  local scenes=("$@")

  for model in "${models[@]}"; do
    local config
    config="$(config_for "${dataset}" "${model}")"
    [[ -f "${config}" ]] || { echo "Missing config: ${config}" >&2; exit 1; }
    validate_strict_config "${config}"
    for scene in "${scenes[@]}"; do
      local output_dir="${output_root}/${model}/${scene}"
      if [[ -f "${output_dir}/eval_metrics.json" ]]; then
        echo "[unisim-one-stage] skip ${dataset}/${model}/${scene}"
        continue
      fi
      if [[ -e "${output_dir}" ]]; then
        if [[ "${RESTART_INCOMPLETE:-0}" != "1" ]]; then
          echo "[unisim-one-stage] incomplete output: ${output_dir}" >&2
          echo "Rerun with RESTART_INCOMPLETE=1 to rebuild it." >&2
          exit 1
        fi
        case "${output_dir}" in
          "${output_root}"/*) ;;
          *) echo "Unsafe cleanup target: ${output_dir}" >&2; exit 1 ;;
        esac
        echo "[unisim-one-stage] remove incomplete ${output_dir}"
        find "${output_dir}" -depth -delete
      fi
      echo "[unisim-one-stage] run ${dataset}/${model}/${scene} config=${config}"
      CUDA_VISIBLE_DEVICES="${gpu_ids}" \
      PYTHON_BIN="${python_bin}" \
      DATA_ROOT="${data_root}" \
      OUTPUT_ROOT="${output_root}" \
      CONFIG="${config}" \
      JSON_ONLY=1 \
      EVAL_SIM3_BASELINE=0 \
        bash run_single.sh "${dataset}" "${scene}" "${model}"
    done
    "${python_bin}" scripts/summarize_eval_metrics.py "${output_root}/${model}"
  done
}

echo "[unisim-one-stage] Waymo first"
run_dataset waymo "${waymo_data_root}" "${waymo_output_root}" "${waymo_scenes[@]}"

if [[ "${WAYMO_ONLY:-0}" == "1" ]]; then
  echo "[unisim-one-stage] Waymo complete; WAYMO_ONLY=1"
  exit 0
fi

echo "[unisim-one-stage] NuScenes after Waymo"
run_dataset nuscenes "${nuscenes_data_root}" "${nuscenes_output_root}" "${nuscenes_scenes[@]}"

echo "[unisim-one-stage] complete"
echo "Waymo: ${waymo_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
echo "NuScenes: ${nuscenes_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
