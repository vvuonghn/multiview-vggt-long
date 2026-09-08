#!/usr/bin/env bash
set -euo pipefail

# Finish the missing Waymo backbones first, then evaluate all four backbones
# on NuScenes. A scene with eval_metrics.json is treated as complete and skipped
# by scripts/run_joint_visual_benchmark.sh.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

export PYTHON_BIN="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

waymo_data_root="${WAYMO_DATA_ROOT:-data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"
waymo_output_root="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview}"
nuscenes_output_root="${NUSCENES_OUTPUT_ROOT:-exps/nuscenes-multiview}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python environment is not executable: ${PYTHON_BIN}" >&2
    exit 1
fi
if [[ ! -d "${waymo_data_root}" ]]; then
    echo "Waymo data root does not exist: ${waymo_data_root}" >&2
    exit 1
fi
if [[ ! -d "${nuscenes_data_root}" ]]; then
    echo "NuScenes data root does not exist: ${nuscenes_data_root}" >&2
    exit 1
fi

mapfile -t waymo_scenes < <(
    find "${waymo_data_root}" -mindepth 1 -maxdepth 1 -type d \
        -name '[0-9]*' -printf '%f\n' | sort
)
mapfile -t nuscenes_scenes < <(
    find "${nuscenes_data_root}" -mindepth 1 -maxdepth 1 -type d \
        -name 'scene-*' -printf '%f\n' | sort
)

if (( ${#waymo_scenes[@]} == 0 )); then
    echo "No Waymo sequence IDs found under ${waymo_data_root}" >&2
    exit 1
fi
if (( ${#nuscenes_scenes[@]} == 0 )); then
    echo "No NuScenes scene IDs found under ${nuscenes_data_root}" >&2
    exit 1
fi

required_paths=(
    weights/model.pt
    weights/vggt_omega_1b_512.pt
    weights/Pi3/model.safetensors
    weights/map_anything
)
for required_path in "${required_paths[@]}"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "Required model weight is missing: ${required_path}" >&2
        exit 1
    fi
done
"${PYTHON_BIN}" -c "import mapanything" >/dev/null

waymo_models=(Map Pi3)
waymo_configs=(
    configs/joint-visual-multiscale-waymo-map.yaml
    configs/joint-visual-multiscale-waymo-pi3.yaml
)
nuscenes_models=(VGGT VGGT-Omega Pi3 Map)
nuscenes_configs=(
    configs/joint-visual-multiscale-nuscenes-tuned.yaml
    configs/joint-visual-multiscale-nuscenes-vggt-omega.yaml
    configs/joint-visual-multiscale-nuscenes-pi3.yaml
    configs/joint-visual-multiscale-nuscenes-map.yaml
)

echo "Python: ${PYTHON_BIN}"
echo "CUDA device(s): ${CUDA_VISIBLE_DEVICES}"
echo "Waymo: ${#waymo_scenes[@]} sequences; models: ${waymo_models[*]}"
echo "NuScenes: ${#nuscenes_scenes[@]} scenes; models: ${nuscenes_models[*]}"

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "Preflight completed; no experiments were started."
    exit 0
fi

for index in "${!waymo_models[@]}"; do
    model="${waymo_models[index]}"
    config="${waymo_configs[index]}"
    output_root="${waymo_output_root}/${model}"
    echo "========== Waymo / ${model} =========="
    bash scripts/run_joint_visual_benchmark.sh \
        waymo "${config}" "${output_root}" "${waymo_scenes[@]}"
    "${PYTHON_BIN}" report.py --exp_root "${output_root}" --no_plots
    "${PYTHON_BIN}" scripts/summarize_eval_metrics.py "${output_root}"
done

echo "========== Waymo gate completed; starting NuScenes =========="

for index in "${!nuscenes_models[@]}"; do
    model="${nuscenes_models[index]}"
    config="${nuscenes_configs[index]}"
    output_root="${nuscenes_output_root}/${model}"
    echo "========== NuScenes / ${model} =========="
    bash scripts/run_joint_visual_benchmark.sh \
        nuscenes "${config}" "${output_root}" "${nuscenes_scenes[@]}"
    "${PYTHON_BIN}" scripts/summarize_eval_metrics.py "${output_root}"
done

echo "========== All requested experiments completed =========="
echo "Waymo: ${waymo_output_root}/{Map,Pi3}/<ID>/eval_metrics.json"
echo "NuScenes: ${nuscenes_output_root}/{VGGT,VGGT-Omega,Pi3,Map}/<ID>/eval_metrics.json"

