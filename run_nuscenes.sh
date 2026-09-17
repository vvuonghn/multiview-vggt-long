#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

data_root="${NUSCENES_DATA_ROOT:-${repo_root}/data/nuscenes}"
output_root="${NUSCENES_OUTPUT_ROOT:-${repo_root}/exps/nuscenes-multiview/runs}"
read -r -a models <<< "${NUSCENES_MODELS:-${MODELS:-VGGT}}"

if [[ -n "${NUSCENES_SCENES:-}" ]]; then
    read -r -a scenes <<< "${NUSCENES_SCENES}"
else
    mapfile -t scenes < <(
        find "${data_root}" -mindepth 1 -maxdepth 1 -type d \
            -name 'scene-*' -printf '%f\n' | sort
    )
fi
(( ${#models[@]} > 0 )) || { echo "NUSCENES_MODELS is empty" >&2; exit 1; }
(( ${#scenes[@]} > 0 )) || { echo "No NuScenes scenes found under ${data_root}" >&2; exit 1; }

for model in "${models[@]}"; do
    for scene in "${scenes[@]}"; do
        DATA_ROOT="${data_root}" OUTPUT_ROOT="${output_root}" \
            bash "${repo_root}/run_single.sh" nuscenes "${scene}" "${model}"
    done
    if [[ "${PREFLIGHT_ONLY:-0}" != "1" ]]; then
        "${PYTHON_BIN:-python}" scripts/summarize_eval_metrics.py "${output_root}/${model}"
    fi
done

echo "NuScenes outputs: ${output_root}/<MODEL>/<SCENE>/"
