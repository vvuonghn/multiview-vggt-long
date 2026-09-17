#!/usr/bin/env bash
set -euo pipefail

# Required order:
#   1. Run every requested model on Waymo.
#   2. Select one winner with the frozen Waymo gate.
#   3. Run only that winner on NuScenes.
#   4. Report the frozen NuScenes gate.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-python}"
waymo_data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-${repo_root}/data/nuscenes}"
waymo_output_root="${WAYMO_OUTPUT_ROOT:-${repo_root}/exps/waymo-multiview/run-all}"
nuscenes_output_root="${NUSCENES_OUTPUT_ROOT:-${repo_root}/exps/nuscenes-multiview/run-all}"
waymo_baseline_root="${WAYMO_BASELINE_ROOT:-${repo_root}/exps/waymo-multiview}"
nuscenes_baseline_root="${NUSCENES_BASELINE_ROOT:-${repo_root}/exps/nuscenes-multiview}"
read -r -a models <<< "${MODELS:-VGGT VGGT-Omega Pi3 Map}"

if [[ -n "${WAYMO_SCENES:-}" ]]; then
    read -r -a waymo_scenes <<< "${WAYMO_SCENES}"
else
    mapfile -t waymo_scenes < <(
        find "${waymo_data_root}" -mindepth 1 -maxdepth 1 -type d \
            -name '[0-9]*' -printf '%f\n' | sort
    )
fi
if [[ -n "${NUSCENES_SCENES:-}" ]]; then
    read -r -a nuscenes_scenes <<< "${NUSCENES_SCENES}"
else
    mapfile -t nuscenes_scenes < <(
        find "${nuscenes_data_root}" -mindepth 1 -maxdepth 1 -type d \
            -name 'scene-*' -printf '%f\n' | sort
    )
fi

(( ${#models[@]} > 0 )) || { echo "MODELS is empty" >&2; exit 1; }
(( ${#waymo_scenes[@]} > 0 )) || { echo "No Waymo scenes found" >&2; exit 1; }
(( ${#nuscenes_scenes[@]} > 0 )) || { echo "No NuScenes scenes found" >&2; exit 1; }

echo "========== PHASE 1: WAYMO =========="
WAYMO_DATA_ROOT="${waymo_data_root}" \
WAYMO_OUTPUT_ROOT="${waymo_output_root}" \
MODELS="${models[*]}" \
WAYMO_SCENES="${waymo_scenes[*]}" \
bash "${repo_root}/run_waymo.sh"

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "Preflight completed; NuScenes is intentionally not started before selection."
    exit 0
fi

echo "========== WAYMO GATE =========="
winner="$(
    "${python_bin}" scripts/benchmark_gate.py select-waymo \
        --candidate-root "${waymo_output_root}" \
        --baseline-root "${waymo_baseline_root}" \
        --models "${models[@]}" \
        --scenes "${waymo_scenes[@]}"
)"
echo "Selected Waymo winner: ${winner}"

echo "========== PHASE 2: NUSCENES / ${winner} =========="
NUSCENES_DATA_ROOT="${nuscenes_data_root}" \
NUSCENES_OUTPUT_ROOT="${nuscenes_output_root}" \
NUSCENES_MODELS="${winner}" \
NUSCENES_SCENES="${nuscenes_scenes[*]}" \
bash "${repo_root}/run_nuscenes.sh"

echo "========== NUSCENES GATE =========="
"${python_bin}" scripts/benchmark_gate.py report-nuscenes \
    --candidate-root "${nuscenes_output_root}" \
    --baseline-root "${nuscenes_baseline_root}" \
    --model "${winner}" \
    --scenes "${nuscenes_scenes[@]}"

echo "Waymo metrics: ${waymo_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
echo "NuScenes metrics: ${nuscenes_output_root}/${winner}/<SCENE>/eval_metrics.json"
echo "Camera-pose PLY/PNG: ${POSE_OUTPUT_ROOT:-${repo_root}/tools/campose/Pose}/<DATASET>/<SCENE>/<MODEL>/"
