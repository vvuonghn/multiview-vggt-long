#!/usr/bin/env bash
set -euo pipefail

# Fair evaluation runner for the improved pose-consistent re-fusion version.
#
# Order enforced by this script:
#   1. Run every requested model on all Waymo scenes.
#   2. Compare against the frozen per-model outputs and apply the 10% gate.
#   3. Select exactly one Waymo winner by RRE, then Chamfer, then ATE.
#   4. Run only that frozen winner on NuScenes.
#
# After a scene has valid pre-rig-aware and final metrics, every other artifact
# inside that scene output directory is deleted. Failed/incomplete scenes are
# retained for debugging and are replaced safely when the script is resumed.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"

waymo_data_root="${WAYMO_DATA_ROOT:-${repo_root}/data/waymo}"
nuscenes_data_root="${NUSCENES_DATA_ROOT:-/home/dal812658/work/data/nuscenes}"

waymo_output_root="${WAYMO_IMPROVE_ROOT:-/home/dal812658/work/code/multiview-vggt-long/exps/waymo-multiview/improve}"
nuscenes_output_root="${NUSCENES_IMPROVE_ROOT:-/home/dal812658/work/code/multiview-vggt-long/exps/nuscenes-multiview/improve}"

# Existing completed outputs are evaluation-only baselines for the gate.
waymo_baseline_root="${WAYMO_BASELINE_ROOT:-/home/dal812658/work/code/multiview-vggt-long/exps/waymo-multiview}"
nuscenes_baseline_root="${NUSCENES_BASELINE_ROOT:-/home/dal812658/work/code/multiview-vggt-long/exps/nuscenes-multiview}"

read -r -a models <<< "${MODELS:-VGGT VGGT-Omega Pi3 Map}"

waymo_camera_order="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT"
nuscenes_camera_order="CAM_FRONT,CAM_FRONT_LEFT,CAM_BACK_LEFT,CAM_BACK,CAM_BACK_RIGHT,CAM_FRONT_RIGHT"

waymo_config_for() {
    case "$1" in
        VGGT) echo "configs/tuning/joint-visual-waymo-pose-refusion.yaml" ;;
        VGGT-Omega) echo "configs/tuning/joint-visual-waymo-vggt-omega-pose-refusion.yaml" ;;
        Pi3) echo "configs/tuning/joint-visual-waymo-pi3-pose-refusion.yaml" ;;
        Map) echo "configs/tuning/joint-visual-waymo-map-pose-refusion.yaml" ;;
        *) echo "Unsupported model: $1" >&2; return 2 ;;
    esac
}

nuscenes_config_for() {
    case "$1" in
        VGGT) echo "configs/tuning/joint-visual-nuscenes-pose-refusion.yaml" ;;
        VGGT-Omega) echo "configs/tuning/joint-visual-nuscenes-vggt-omega-pose-refusion.yaml" ;;
        Pi3) echo "configs/tuning/joint-visual-nuscenes-pi3-pose-refusion.yaml" ;;
        Map) echo "configs/tuning/joint-visual-nuscenes-map-pose-refusion.yaml" ;;
        *) echo "Unsupported model: $1" >&2; return 2 ;;
    esac
}

require_file() {
    [[ -f "$1" ]] || { echo "Missing required file: $1" >&2; exit 1; }
}

validate_metrics() {
    "${python_bin}" - "$1" <<'PY'
import json
import math
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    metrics = json.load(handle)
required = (
    ("trajectory", "ATE_RMSE"),
    ("trajectory", "RTE_RMSE"),
    ("trajectory", "RRE_RMSE"),
    ("pcd_after_icp", "acc"),
    ("pcd_after_icp", "comp"),
    ("pcd_after_icp", "chamfer"),
)
for group, key in required:
    value = metrics[group][key]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid metric {group}.{key}: {value!r}")
PY
}

assert_scene_path() {
    local scene_dir root_dir resolved_scene resolved_root
    scene_dir="$1"
    root_dir="$2"
    resolved_scene="$(realpath -m "${scene_dir}")"
    resolved_root="$(realpath -m "${root_dir}")"
    [[ "${resolved_scene}" == "${resolved_root}/"* ]] || {
        echo "Refusing unsafe scene path outside output root: ${resolved_scene}" >&2
        exit 1
    }
    [[ "${resolved_scene}" != "${resolved_root}" ]] || {
        echo "Refusing to operate on output root itself: ${resolved_root}" >&2
        exit 1
    }
}

clear_incomplete_scene() {
    local scene_dir root_dir
    scene_dir="$1"
    root_dir="$2"
    assert_scene_path "${scene_dir}" "${root_dir}"
    if [[ -d "${scene_dir}" && ! -f "${scene_dir}/eval_metrics.json" ]]; then
        echo "CLEAR incomplete scene: ${scene_dir}"
        find "${scene_dir}" -mindepth 1 -depth -delete
    fi
}

keep_metrics_only() {
    local scene_dir root_dir metrics sim3_metrics
    scene_dir="$1"
    root_dir="$2"
    metrics="${scene_dir}/eval_metrics.json"
    sim3_metrics="${scene_dir}/sim3_eval_metrics.json"
    assert_scene_path "${scene_dir}" "${root_dir}"
    validate_metrics "${sim3_metrics}"
    validate_metrics "${metrics}"
    find "${scene_dir}" -mindepth 1 -depth \
        ! -path "${sim3_metrics}" \
        ! -path "${metrics}" \
        -delete
    echo "KEPT only ${sim3_metrics} and ${metrics}"
}

run_scene() {
    local dataset model scene config data_root output_root camera_order traj_camera
    dataset="$1"
    model="$2"
    scene="$3"
    config="$4"
    data_root="$5"
    output_root="$6"
    camera_order="$7"
    traj_camera="$8"

    local data_dir image_dir scene_dir metrics
    data_dir="${data_root}/${scene}"
    image_dir="${data_dir}/image"
    scene_dir="${output_root}/${model}/${scene}"
    metrics="${scene_dir}/eval_metrics.json"

    [[ -d "${image_dir}" ]] || { echo "Missing image directory: ${image_dir}" >&2; exit 1; }
    if [[ -f "${scene_dir}/sim3_eval_metrics.json" && -f "${metrics}" ]]; then
        validate_metrics "${metrics}"
        keep_metrics_only "${scene_dir}" "${output_root}"
        echo "SKIP completed ${dataset}/${model}/${scene}"
        return
    fi

    clear_incomplete_scene "${scene_dir}" "${output_root}"
    mkdir -p "${scene_dir}"

    echo "RUN ${dataset}/${model}/${scene}"
    CUDA_VISIBLE_DEVICES="${gpu_ids}" "${python_bin}" \
        vggt-long-multiview-parallel.py \
        --image_dir "${image_dir}" \
        --config "${config}" \
        --camera_order "${camera_order}" \
        --loop_camera "${traj_camera}" \
        --traj_camera "${traj_camera}" \
        --save_dir "${scene_dir}"

    eval_args=(
        --GT "${data_dir}"
        --pred "${scene_dir}"
        --report_dir "${scene_dir}"
        --config "${config}"
        --camera_order "${camera_order}"
        --traj_camera "${traj_camera}"
        --eval_pcd
        --eval_traj
        --eval_all_cameras
    )
    if [[ "${dataset}" == "nuscenes" ]]; then
        eval_args+=(--gt_cameras "${camera_order}")
    fi
    "${python_bin}" eval/eval_waymo.py \
        "${eval_args[@]}" \
        --pred "${scene_dir}/_alignment_variants/sim3" \
        --metrics_name sim3_eval_metrics.json
    "${python_bin}" eval/eval_waymo.py "${eval_args[@]}"
    keep_metrics_only "${scene_dir}" "${output_root}"
}

if [[ ! -x "${python_bin}" ]]; then
    echo "Python is not executable: ${python_bin}" >&2
    exit 1
fi
[[ -d "${waymo_data_root}" ]] || { echo "Missing Waymo root: ${waymo_data_root}" >&2; exit 1; }
[[ -d "${nuscenes_data_root}" ]] || { echo "Missing NuScenes root: ${nuscenes_data_root}" >&2; exit 1; }

for model in "${models[@]}"; do
    require_file "$(waymo_config_for "${model}")"
    require_file "$(nuscenes_config_for "${model}")"
done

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
(( ${#waymo_scenes[@]} > 0 )) || { echo "No Waymo scenes found" >&2; exit 1; }
(( ${#nuscenes_scenes[@]} > 0 )) || { echo "No NuScenes scenes found" >&2; exit 1; }

mkdir -p "${waymo_output_root}" "${nuscenes_output_root}"

echo "========== PHASE 1: WAYMO =========="
for model in "${models[@]}"; do
    config="$(waymo_config_for "${model}")"
    for scene in "${waymo_scenes[@]}"; do
        run_scene waymo "${model}" "${scene}" "${config}" \
            "${waymo_data_root}" "${waymo_output_root}" \
            "${waymo_camera_order}" FRONT
    done
done

echo "========== WAYMO GATE =========="
winner="$("${python_bin}" - \
    "${waymo_output_root}" "${waymo_baseline_root}" \
    "${waymo_scenes[*]}" "${models[*]}" <<'PY'
import json
import math
import pathlib
import sys

candidate_root = pathlib.Path(sys.argv[1])
baseline_root = pathlib.Path(sys.argv[2])
scenes = sys.argv[3].split()
models = sys.argv[4].split()

def load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)

def values(metrics):
    return {
        "ATE": float(metrics["trajectory"]["ATE_RMSE"]),
        "RTE": float(metrics["trajectory"]["RTE_RMSE"]),
        "RRE": float(metrics["trajectory"]["RRE_RMSE"]),
        "Chamfer": float(metrics["pcd_after_icp"]["chamfer"]),
    }

accepted = []
for model in models:
    rows = []
    valid = True
    for scene in scenes:
        candidate_path = candidate_root / model / scene / "eval_metrics.json"
        baseline_path = baseline_root / model / scene / "eval_metrics.json"
        if not candidate_path.exists() or not baseline_path.exists():
            print(f"REJECT {model}: missing candidate/baseline for {scene}", file=sys.stderr)
            valid = False
            break
        candidate = values(load(candidate_path))
        baseline = values(load(baseline_path))
        for metric in ("ATE", "RTE", "Chamfer"):
            if candidate[metric] > 1.10 * baseline[metric]:
                print(
                    f"REJECT {model}/{scene}: {metric} "
                    f"{candidate[metric]:.6f} > 110% baseline {baseline[metric]:.6f}",
                    file=sys.stderr,
                )
                valid = False
        rows.append(candidate)
    if not valid:
        continue
    mean = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
    accepted.append((model, mean))
    print(f"PASS {model}: {mean}", file=sys.stderr)

if not accepted:
    raise SystemExit("No Waymo candidate passed the gate")

# Primary RRE. Candidates inside the 0.01-degree tie band are ordered by
# Chamfer, then ATE, exactly as required by the repository protocol.
best_rre = min(mean["RRE"] for _, mean in accepted)
tied = [(model, mean) for model, mean in accepted if mean["RRE"] <= best_rre + 0.01]
tied.sort(key=lambda item: (item[1]["Chamfer"], item[1]["ATE"], item[1]["RRE"]))
print(tied[0][0])
PY
)"

echo "Selected Waymo winner: ${winner}"

echo "========== PHASE 2: NUSCENES / ${winner} =========="
nuscenes_config="$(nuscenes_config_for "${winner}")"
for scene in "${nuscenes_scenes[@]}"; do
    run_scene nuscenes "${winner}" "${scene}" "${nuscenes_config}" \
        "${nuscenes_data_root}" "${nuscenes_output_root}" \
        "${nuscenes_camera_order}" CAM_FRONT
done

echo "========== NUSCENES GATE REPORT =========="
"${python_bin}" - \
    "${nuscenes_output_root}" "${nuscenes_baseline_root}" \
    "${nuscenes_scenes[*]}" "${winner}" <<'PY'
import json
import pathlib
import sys

candidate_root = pathlib.Path(sys.argv[1])
baseline_root = pathlib.Path(sys.argv[2])
scenes = sys.argv[3].split()
model = sys.argv[4]

def load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)

def values(metrics):
    return {
        "ATE": float(metrics["trajectory"]["ATE_RMSE"]),
        "RTE": float(metrics["trajectory"]["RTE_RMSE"]),
        "RRE": float(metrics["trajectory"]["RRE_RMSE"]),
        "Chamfer": float(metrics["pcd_after_icp"]["chamfer"]),
    }

candidate_rows = []
baseline_rows = []
for scene in scenes:
    candidate_rows.append(load(candidate_root / model / scene / "eval_metrics.json"))
    baseline_path = baseline_root / model / scene / "eval_metrics.json"
    if not baseline_path.exists():
        raise SystemExit(f"Missing frozen NuScenes baseline: {baseline_path}")
    baseline_rows.append(load(baseline_path))

def mean(rows):
    parsed = [values(row) for row in rows]
    return {key: sum(row[key] for row in parsed) / len(parsed) for key in parsed[0]}

candidate = mean(candidate_rows)
baseline = mean(baseline_rows)
change = {
    key: 100.0 * (candidate[key] / baseline[key] - 1.0)
    for key in candidate
}
print(f"Frozen baseline ({model}): {baseline}")
print(f"Improved candidate ({model}): {candidate}")
print(f"Relative change (%; lower is better): {change}")
if candidate["RRE"] > 1.10 * baseline["RRE"]:
    print("GATE: dataset-specific only (mean NuScenes RRE regressed by more than 10%).")
else:
    print("GATE: eligible as shared default.")
PY

echo "========== COMPLETE =========="
echo "Waymo metrics: ${waymo_output_root}/<MODEL>/<SAMPLE>/eval_metrics.json"
echo "NuScenes metrics: ${nuscenes_output_root}/${winner}/<SAMPLE>/eval_metrics.json"
echo "Only sim3_eval_metrics.json and eval_metrics.json are retained in every completed sample directory."
