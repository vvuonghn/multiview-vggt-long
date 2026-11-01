#!/usr/bin/env bash
set -euo pipefail

# Resume the fixed 7-scene Waymo + 7-scene NuScenes benchmark. Completed
# metrics are never reconstructed; every newly completed scene is pruned to
# JSON by run_single.sh before the next scene starts.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
waymo_data_root="${WAYMO_DATA_ROOT:-data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-data/nuscenes}"
waymo_output_root="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview/run-all-json}"
nuscenes_output_root="${NUSCENES_OUTPUT_ROOT:-exps/nuscenes-multiview/run-all-json}"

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

run_missing() {
  local dataset="$1"
  local data_root="$2"
  local output_root="$3"
  shift 3
  local scenes=("$@")

  for model in "${models[@]}"; do
    for scene in "${scenes[@]}"; do
      local output_dir="${output_root}/${model}/${scene}"
      if [[ -f "${output_dir}/eval_metrics.json" ]]; then
        echo "[resume-json] skip ${dataset}/${model}/${scene}"
        continue
      fi
      if [[ -e "${output_dir}" ]]; then
        if [[ "${RESTART_INCOMPLETE:-0}" != "1" ]]; then
          echo "[resume-json] incomplete output blocks resume: ${output_dir}" >&2
          echo "Rerun with RESTART_INCOMPLETE=1 to delete and rebuild only this incomplete scene." >&2
          exit 1
        fi
        case "${output_dir}" in
          "${output_root}"/*) ;;
          *)
            echo "[resume-json] refusing unsafe cleanup outside ${output_root}: ${output_dir}" >&2
            exit 1
            ;;
        esac
        echo "[resume-json] remove incomplete generated scene: ${output_dir}"
        find "${output_dir}" -depth -delete
      fi
      echo "[resume-json] run ${dataset}/${model}/${scene}"
      CUDA_VISIBLE_DEVICES="${gpu_ids}" \
      PYTHON_BIN="${python_bin}" \
      JSON_ONLY=1 \
      DATA_ROOT="${data_root}" \
      OUTPUT_ROOT="${output_root}" \
        bash run_single.sh "${dataset}" "${scene}" "${model}"
    done
    "${python_bin}" scripts/summarize_eval_metrics.py "${output_root}/${model}"
  done
}

run_missing waymo "${waymo_data_root}" "${waymo_output_root}" "${waymo_scenes[@]}"
if [[ "${WAYMO_ONLY:-0}" == "1" ]]; then
  echo "[resume-json] Waymo complete; WAYMO_ONLY=1, stopping before NuScenes"
  exit 0
fi
run_missing nuscenes "${nuscenes_data_root}" "${nuscenes_output_root}" "${nuscenes_scenes[@]}"

echo "[resume-json] complete"
echo "Waymo: ${waymo_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
echo "NuScenes: ${nuscenes_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
