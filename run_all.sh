#!/usr/bin/env bash
set -euo pipefail

# Run each model independently with its dataset-specific configuration.
# Waymo is completed first, then the same requested models run on NuScenes.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

waymo_data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-${repo_root}/data/nuscenes}"
waymo_output_root="${WAYMO_OUTPUT_ROOT:-${repo_root}/exps/waymo-multiview/run-all}"
nuscenes_output_root="${NUSCENES_OUTPUT_ROOT:-${repo_root}/exps/nuscenes-multiview/run-all}"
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

echo "========== PHASE 2: NUSCENES =========="
NUSCENES_DATA_ROOT="${nuscenes_data_root}" \
NUSCENES_OUTPUT_ROOT="${nuscenes_output_root}" \
NUSCENES_MODELS="${models[*]}" \
NUSCENES_SCENES="${nuscenes_scenes[*]}" \
bash "${repo_root}/run_nuscenes.sh"

echo "Waymo metrics: ${waymo_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
echo "NuScenes metrics: ${nuscenes_output_root}/<MODEL>/<SCENE>/eval_metrics.json"
echo "Camera-pose PLY/PNG: ${POSE_OUTPUT_ROOT:-${repo_root}/tools/campose/Pose}/<DATASET>/<SCENE>/<MODEL>/"
