#!/usr/bin/env bash
set -euo pipefail

# Run each selected backbone on Waymo first, then NuScenes. Outputs use the
# stable layout exps/<dataset>-multiview/<MODEL>/<scene-id>.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

export PYTHON_BIN="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export KEEP_METRICS_ONLY="${KEEP_METRICS_ONLY:-1}"

if [[ "${KEEP_METRICS_ONLY}" != "0" && "${KEEP_METRICS_ONLY}" != "1" ]]; then
    echo "KEEP_METRICS_ONLY must be 0 or 1" >&2
    exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python environment is not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

waymo_output="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview/reproduce-b727909}"
nuscenes_output="${NUSCENES_OUTPUT_ROOT:-exps/nuscenes-multiview/reproduce-b727909}"
waymo_data_root="${WAYMO_DATA_ROOT:-data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"
default_models="VGGT VGGT-Omega Pi3 Map"
read -r -a waymo_models <<< "${MODELS:-${default_models}}"
read -r -a nuscenes_models <<< "${NUSCENES_MODELS:-${MODELS:-${default_models}}}"

config_for() {
    local dataset="$1"
    local model="$2"
    case "${dataset}/${model}" in
        waymo/VGGT) echo "${WAYMO_VGGT_CONFIG:-configs/joint-visual-multiscale-waymo-tuned.yaml}" ;;
        waymo/VGGT-Omega) echo "${WAYMO_VGGT_OMEGA_CONFIG:-configs/joint-visual-multiscale-waymo-vggt-omega.yaml}" ;;
        waymo/Pi3) echo "${WAYMO_PI3_CONFIG:-configs/joint-visual-multiscale-waymo-pi3.yaml}" ;;
        waymo/Map) echo "${WAYMO_MAP_CONFIG:-configs/joint-visual-multiscale-waymo-map.yaml}" ;;
        nuscenes/VGGT) echo "${NUSCENES_VGGT_CONFIG:-configs/joint-visual-multiscale-nuscenes-tuned.yaml}" ;;
        nuscenes/VGGT-Omega) echo "${NUSCENES_VGGT_OMEGA_CONFIG:-configs/joint-visual-multiscale-nuscenes-vggt-omega.yaml}" ;;
        nuscenes/Pi3) echo "${NUSCENES_PI3_CONFIG:-configs/joint-visual-multiscale-nuscenes-pi3.yaml}" ;;
        nuscenes/Map) echo "${NUSCENES_MAP_CONFIG:-configs/joint-visual-multiscale-nuscenes-map.yaml}" ;;
        *) echo "Unsupported model for run_all.sh: ${model}" >&2; return 2 ;;
    esac
}

check_model_requirements() {
    local model="$1"
    case "${model}" in
        VGGT)
            [[ -f weights/model.pt ]] || {
                echo "Missing weights/model.pt; run scripts/download_weights.sh." >&2
                return 1
            }
            ;;
        VGGT-Omega)
            [[ -f weights/vggt_omega_1b_512.pt ]] || {
                echo "Missing weights/vggt_omega_1b_512.pt; run scripts/setup_vggt_omega.sh." >&2
                return 1
            }
            ;;
        Pi3)
            [[ -f weights/Pi3/model.safetensors ]] || {
                echo "Missing weights/Pi3/model.safetensors; download yyfz233/Pi3 into weights/Pi3." >&2
                return 1
            }
            ;;
        Map)
            [[ -d weights/map_anything ]] || {
                echo "Missing weights/map_anything; download facebook/map-anything into weights/map_anything." >&2
                return 1
            }
            "${PYTHON_BIN}" -c "import mapanything" >/dev/null 2>&1 || {
                echo "The mapanything Python package is not installed in ${PYTHON_BIN}." >&2
                return 1
            }
            ;;
    esac
}

if [[ ! -d "${waymo_data_root}" ]]; then
    echo "Waymo data root does not exist: ${waymo_data_root}" >&2
    exit 1
fi
if [[ ! -d "${nuscenes_data_root}" ]]; then
    echo "NuScenes data root does not exist: ${nuscenes_data_root}" >&2
    exit 1
fi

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

if (( ${#waymo_scenes[@]} == 0 )); then
    echo "No Waymo sequence IDs found under ${waymo_data_root}" >&2
    exit 1
fi
if (( ${#nuscenes_scenes[@]} == 0 )); then
    echo "No NuScenes scene IDs found under ${nuscenes_data_root}" >&2
    exit 1
fi
if (( ${#waymo_models[@]} == 0 )); then
    echo "MODELS is empty" >&2
    exit 1
fi
for model in "${waymo_models[@]}"; do
    config_for waymo "${model}" >/dev/null
    check_model_requirements "${model}"
done
if (( ${#nuscenes_models[@]} == 0 )); then
    echo "NUSCENES_MODELS is empty" >&2
    exit 1
fi
for model in "${nuscenes_models[@]}"; do
    config_for nuscenes "${model}" >/dev/null
    check_model_requirements "${model}"
done

echo "Python: ${PYTHON_BIN}"
echo "CUDA device(s): ${CUDA_VISIBLE_DEVICES}"
echo "Keep metrics only: ${KEEP_METRICS_ONLY}"
echo "Waymo output: ${waymo_output}"
echo "NuScenes output: ${nuscenes_output}"
echo "Waymo models: ${waymo_models[*]}"
echo "NuScenes models: ${nuscenes_models[*]}"
echo "Waymo sequences: ${#waymo_scenes[@]}"
echo "NuScenes scenes: ${#nuscenes_scenes[@]}"

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "Preflight completed; no experiments were started."
    exit 0
fi

for model in "${waymo_models[@]}"; do
    model_output="${waymo_output}/${model}"
    model_config="$(config_for waymo "${model}")"
    echo "========== Waymo / ${model} =========="
    bash scripts/run_joint_visual_benchmark.sh waymo "${model_config}" "${model_output}" "${waymo_scenes[@]}"
    "${PYTHON_BIN}" report.py --exp_root "${model_output}" --no_plots
    "${PYTHON_BIN}" scripts/summarize_eval_metrics.py "${model_output}"
done

for model in "${nuscenes_models[@]}"; do
    model_output="${nuscenes_output}/${model}"
    model_config="$(config_for nuscenes "${model}")"
    echo "========== NuScenes / ${model} =========="
    bash scripts/run_joint_visual_benchmark.sh nuscenes "${model_config}" "${model_output}" "${nuscenes_scenes[@]}"
    "${PYTHON_BIN}" scripts/summarize_eval_metrics.py "${model_output}"
done

echo "========== Reproduction completed =========="
echo "Pre-rig-aware metrics: ${waymo_output}/<MODEL>/<ID>/sim3_eval_metrics.json"
echo "Waymo metrics: ${waymo_output}/<MODEL>/<ID>/eval_metrics.json"
echo "Pre-rig-aware metrics: ${nuscenes_output}/<MODEL>/<ID>/sim3_eval_metrics.json"
echo "NuScenes metrics: ${nuscenes_output}/<MODEL>/<ID>/eval_metrics.json"

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "Cancelling completed SLURM allocation: ${SLURM_JOB_ID}"
    scancel "${SLURM_JOB_ID}"
fi
