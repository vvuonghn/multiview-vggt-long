#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
output_root="${WAYMO_OUTPUT_ROOT:-${repo_root}/exps/waymo-multiview/runs}"
read -r -a models <<< "${MODELS:-VGGT VGGT-Omega Pi3 Map}"

if [[ -n "${WAYMO_SCENES:-}" ]]; then
    read -r -a scenes <<< "${WAYMO_SCENES}"
else
    mapfile -t scenes < <(
        find "${data_root}" -mindepth 1 -maxdepth 1 -type d \
            -name '[0-9]*' -printf '%f\n' | sort
    )
fi
(( ${#models[@]} > 0 )) || { echo "MODELS is empty" >&2; exit 1; }
(( ${#scenes[@]} > 0 )) || { echo "No Waymo scenes found under ${data_root}" >&2; exit 1; }

for model in "${models[@]}"; do
    for scene in "${scenes[@]}"; do
        DATA_ROOT="${data_root}" OUTPUT_ROOT="${output_root}" \
            bash "${repo_root}/run_single.sh" waymo "${scene}" "${model}"
    done
    if [[ "${PREFLIGHT_ONLY:-0}" != "1" ]]; then
        "${PYTHON_BIN:-python}" scripts/summarize_eval_metrics.py "${output_root}/${model}"
    fi
done

echo "Waymo outputs: ${output_root}/<MODEL>/<SCENE>/"
