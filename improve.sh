#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda is not available on PATH." >&2
    exit 1
fi
eval "$(conda shell.bash hook)"
conda activate vggt-long

python_bin="${PYTHON_BIN:-python}"
chunk_batch_size="${CHUNK_BATCH_SIZE:-2}"
force_reconstruction="${FORCE_RECONSTRUCTION:-0}"
run_nuscenes="${RUN_NUSCENES:-1}"
reuse_json_results="${REUSE_JSON_RESULTS:-1}"
read -r -a models <<< "${MODELS:-VGGT VGGT-Omega Pi3 Map}"

waymo_data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
waymo_experiment_root="${WAYMO_OUTPUT_ROOT:-${repo_root}/exps/waymo-multiview/improve/full-joint-adaptive}"
waymo_source_search_root="${WAYMO_FROZEN_SOURCE_SEARCH_ROOT:-${FROZEN_SOURCE_SEARCH_ROOT:-${repo_root}/exps/waymo-multiview}}"
waymo_explicit_source_root="${WAYMO_FROZEN_SOURCE_ROOT:-${FROZEN_SOURCE_ROOT:-}}"
waymo_output_root="${WAYMO_IMPROVE_OUTPUT_ROOT:-${IMPROVE_OUTPUT_ROOT:-${waymo_experiment_root}/final-json}}"
waymo_work_root="${WAYMO_IMPROVE_WORK_ROOT:-${IMPROVE_WORK_ROOT:-${waymo_experiment_root}/.final-json-work}}"

nuscenes_data_root="${NUSCENES_DATA_ROOT:-${repo_root}/data/nuscenes}"
nuscenes_experiment_root="${NUSCENES_OUTPUT_ROOT:-${repo_root}/exps/nuscenes-multiview/improve/full_joint_adaptive}"
nuscenes_source_search_root="${NUSCENES_FROZEN_SOURCE_SEARCH_ROOT:-${repo_root}/exps/nuscenes-multiview}"
nuscenes_explicit_source_root="${NUSCENES_FROZEN_SOURCE_ROOT:-}"
nuscenes_output_root="${NUSCENES_IMPROVE_OUTPUT_ROOT:-${nuscenes_experiment_root}/final-json}"
nuscenes_work_root="${NUSCENES_IMPROVE_WORK_ROOT:-${nuscenes_experiment_root}/.final-json-work}"

[[ "${chunk_batch_size}" =~ ^[1-9][0-9]*$ ]] || {
    echo "CHUNK_BATCH_SIZE must be a positive integer." >&2
    exit 2
}
[[ "${force_reconstruction}" == "0" || "${force_reconstruction}" == "1" ]] || {
    echo "FORCE_RECONSTRUCTION must be 0 or 1." >&2
    exit 2
}
[[ "${run_nuscenes}" == "0" || "${run_nuscenes}" == "1" ]] || {
    echo "RUN_NUSCENES must be 0 or 1." >&2
    exit 2
}
[[ "${reuse_json_results}" == "0" || "${reuse_json_results}" == "1" ]] || {
    echo "REUSE_JSON_RESULTS must be 0 or 1." >&2
    exit 2
}

waymo_dev_scene=3461811179177118163
case "${WAYMO_STAGE:-all}" in
    dev)
        waymo_scenes=("${waymo_dev_scene}")
        ;;
    all)
        waymo_scenes=(
          16345319168590318167
          183829460855609442
          3156155872654629090
          3461811179177118163
          4058410353286511411
          5200186706748209867
          6104545334635651714
        )
        ;;
    *)
        echo "WAYMO_STAGE must be 'dev' or 'all'." >&2
        exit 2
        ;;
esac

if [[ "${run_nuscenes}" == "1" && "${WAYMO_STAGE:-all}" != "all" ]]; then
    echo "NuScenes is gated on the full Waymo run. Use WAYMO_STAGE=all or RUN_NUSCENES=0." >&2
    exit 2
fi

nuscenes_scenes=(
  scene-0003
  scene-0012
  scene-0013
  scene-0036
  scene-0039
  scene-0092
  scene-0094
)

config_for_model() {
    local dataset="$1"
    local model="$2"
    case "${dataset}:${model}" in
        waymo:VGGT) echo "configs/tuning/joint-visual-waymo-pose-refusion-vt-0p25.yaml" ;;
        waymo:VGGT-Omega) echo "configs/tuning/joint-visual-waymo-vggt-omega-pose-refusion-vt-0p25.yaml" ;;
        waymo:Pi3) echo "configs/tuning/joint-visual-waymo-pi3-pose-refusion-vt-0p25.yaml" ;;
        waymo:Map) echo "configs/tuning/joint-visual-waymo-map-pose-refusion-vt-0p25.yaml" ;;
        nuscenes:VGGT) echo "configs/tuning/joint-visual-nuscenes-pose-refusion.yaml" ;;
        nuscenes:VGGT-Omega) echo "configs/tuning/joint-visual-nuscenes-vggt-omega-pose-refusion.yaml" ;;
        nuscenes:Pi3) echo "configs/tuning/joint-visual-nuscenes-pi3-pose-refusion.yaml" ;;
        nuscenes:Map) echo "configs/tuning/joint-visual-nuscenes-map-pose-refusion.yaml" ;;
        *) echo "Unsupported dataset/model: ${dataset}/${model}" >&2; return 2 ;;
    esac
}

has_complete_frozen_source() {
    local source_dir="$1"
    local manifest="${source_dir}/multiview_frame_manifest.csv"
    local expected_chunks chunk
    [[ -f "${manifest}" \
       && -f "${source_dir}/_alignment_variants/sim3/camera_poses_all_views.txt" ]] \
        || return 1
    expected_chunks="$(awk -F, '
        NR > 1 {
            chunk = $2 + 0
            if (!seen || chunk > max_chunk) max_chunk = chunk
            seen = 1
        }
        END { if (seen) print max_chunk + 1; else print 0 }
    ' "${manifest}")"
    (( expected_chunks > 0 )) || return 1
    for ((chunk = 0; chunk < expected_chunks; chunk++)); do
        [[ -f "${source_dir}/_tmp_results_unaligned/chunk_${chunk}.npy" ]] \
            || return 1
    done
}

resolve_frozen_source() {
    local search_root="$1"
    local explicit_root="$2"
    local work_root="$3"
    local model="$4"
    local scene="$5"
    local candidate tmp_dir timestamp

    if [[ -n "${explicit_root}" ]]; then
        candidate="${explicit_root}/${model}/${scene}"
        has_complete_frozen_source "${candidate}" || return 1
        printf '%s\n' "${candidate}"
        return 0
    fi

    while read -r timestamp tmp_dir; do
        candidate="${tmp_dir%/_tmp_results_unaligned}"
        [[ "${candidate}" == "${work_root}"/* ]] && continue
        if has_complete_frozen_source "${candidate}"; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done < <(
        find "${search_root}" -type f \
            -path "*/${model}/${scene}/_tmp_results_unaligned/chunk_0.npy" \
            -printf '%T@ %h\n' 2>/dev/null | sort -nr
    )
    return 1
}

cleanup_work_dir() {
    local directory="$1"
    local work_root="$2"
    [[ "${directory}" == "${work_root}"/* && -d "${directory}" ]] || return 0
    find "${directory}" -mindepth 1 -delete
    rmdir "${directory}"
}

run_dataset() {
    local dataset="$1"
    local data_root="$2"
    local source_search_root="$3"
    local explicit_source_root="$4"
    local output_root="$5"
    local work_root="$6"
    local camera_order="$7"
    local traj_camera="$8"
    shift 8
    local scenes=("$@")
    local model scene config output_dir work_dir data_dir source_dir
    local -a eval_args

    echo "================ ${dataset^^} PHASE ================"
    for model in "${models[@]}"; do
        config="$(config_for_model "${dataset}" "${model}")"
        [[ -f "${config}" ]] || { echo "Missing config: ${config}" >&2; return 1; }
        echo "================ ${dataset} / ${model} ================"
        for scene in "${scenes[@]}"; do
            echo "---------- ${dataset} / ${model} / ${scene} ----------"
            output_dir="${output_root}/${model}/${scene}"
            work_dir="${work_root}/${dataset}-${model}-${scene}-$$"
            data_dir="${data_root}/${scene}"
            mkdir -p "${output_dir}"

            if [[ "${reuse_json_results}" == "1" \
                && -f "${output_dir}/eval_metrics.json" ]]; then
                echo "Reusing JSON result: ${output_dir}/eval_metrics.json"
                continue
            fi

            if [[ "${force_reconstruction}" != "1" ]] \
                && source_dir="$(resolve_frozen_source \
                    "${source_search_root}" "${explicit_source_root}" "${work_root}" \
                    "${model}" "${scene}")"; then
                echo "Replaying frozen chunks from: ${source_dir}"
                CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${python_bin}" \
                    scripts/replay_frozen_rig_aware.py \
                    --source "${source_dir}" \
                    --data "${data_dir}" \
                    --output "${work_dir}" \
                    --config "${config}" \
                    --camera-order "${camera_order}" \
                    --traj-camera "${traj_camera}"

                eval_args=(
                    --GT "${data_dir}"
                    --pred "${work_dir}"
                    --report_dir "${work_dir}"
                    --config "${config}"
                    --camera_order "${camera_order}"
                    --traj_camera "${traj_camera}"
                    --eval_pcd --eval_traj --eval_all_cameras
                )
                if [[ "${dataset}" == "nuscenes" ]]; then
                    eval_args+=(--gt_cameras "${camera_order}")
                fi
                "${python_bin}" eval/eval_waymo.py "${eval_args[@]}"
            else
                if [[ "${force_reconstruction}" == "1" ]]; then
                    echo "Reconstruction forced with ${chunk_batch_size} chunks per batch."
                else
                    echo "No complete frozen source found; running reconstruction with ${chunk_batch_size} chunks per batch."
                fi
                DATA_ROOT="${data_root}" \
                RUN_OUTPUT_DIR="${work_dir}" \
                PYTHON_BIN="${python_bin}" \
                CONFIG="${config}" \
                CHUNK_BATCH_SIZE="${chunk_batch_size}" \
                JSON_ONLY=1 \
                CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
                bash run_single.sh "${dataset}" "${scene}" "${model}"
            fi

            [[ -f "${work_dir}/eval_metrics.json" ]] || {
                echo "Missing final metrics: ${work_dir}/eval_metrics.json" >&2
                return 1
            }
            install -m 0644 "${work_dir}/eval_metrics.json" "${output_dir}/eval_metrics.json"
            cleanup_work_dir "${work_dir}" "${work_root}"
            echo "Saved JSON result: ${output_dir}/eval_metrics.json"
        done

        echo "================ SUMMARY: ${dataset} / ${model} ================"
        "${python_bin}" scripts/summarize_eval_metrics.py \
            "${output_root}/${model}" --trajectory-camera "${traj_camera}"
    done

    if [[ -n "${explicit_source_root}" ]]; then
        echo "${dataset} frozen source root: ${explicit_source_root}"
    else
        echo "${dataset} frozen sources: newest complete run under ${source_search_root}"
    fi
    echo "${dataset} JSON outputs: ${output_root}"
}

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-32}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-32}"

# The Waymo gate must finish successfully before NuScenes starts.
run_dataset \
    waymo \
    "${waymo_data_root}" \
    "${waymo_source_search_root}" \
    "${waymo_explicit_source_root}" \
    "${waymo_output_root}" \
    "${waymo_work_root}" \
    "FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT" \
    "FRONT" \
    "${waymo_scenes[@]}"

if [[ "${run_nuscenes}" == "1" ]]; then
    run_dataset \
        nuscenes \
        "${nuscenes_data_root}" \
        "${nuscenes_source_search_root}" \
        "${nuscenes_explicit_source_root}" \
        "${nuscenes_output_root}" \
        "${nuscenes_work_root}" \
        "CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT" \
        "CAM_FRONT" \
        "${nuscenes_scenes[@]}"
fi

echo "Final improve run completed for: ${models[*]}"
echo "Reconstruction chunk batch size: ${chunk_batch_size}"
