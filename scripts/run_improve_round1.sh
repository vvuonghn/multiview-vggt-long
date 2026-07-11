#!/usr/bin/env bash
set -euo pipefail

scene_id="${1:-3461811179177118163}"
output_root="exps/waymo-multiview/improve"

run_method() {
    local method_name="$1"
    local config_path="$2"

    echo "============================================================"
    echo "Running ${method_name} with ${config_path}"
    echo "============================================================"

    if bash scripts/run_waymo_improve_one.sh "${method_name}" "${scene_id}" "${config_path}"; then
        echo "[OK] ${method_name}"
    else
        echo "[FAILED] ${method_name}"
    fi
}

if [[ ! -f "${output_root}/baseline/${scene_id}/eval_metrics.json" ]]; then
    run_method "baseline" "configs/multiview-waymo.yaml"
fi

run_method "robust-rig" "configs/improve/robust-rig.yaml"
run_method "dynamic-mask" "configs/improve/dynamic-mask.yaml"
run_method "se3-alignment" "configs/improve/se3-alignment.yaml"
run_method "overlap-alignment" "configs/improve/overlap-alignment.yaml"
run_method "loop-opt" "configs/improve/loop-opt.yaml"
run_method "refuse-geometry" "configs/improve/refuse-geometry.yaml"

python - <<'PY'
import json
from pathlib import Path

scene_id = "3461811179177118163"
root = Path("exps/waymo-multiview/improve")
methods = [
    ("baseline", "baseline"),
    ("improve/robust-rig", "robust-rig"),
    ("improve/dynamic-mask", "dynamic-mask"),
    ("improve/se3-alignment", "se3-alignment"),
    ("improve/overlap-alignment", "overlap-alignment"),
    ("improve/loop-opt", "loop-opt"),
    ("improve/refuse-geometry", "refuse-geometry"),
]

def load_metrics(method_dir):
    path = root / method_dir / scene_id / "eval_metrics.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    try:
        return {
            "ATE": float(data["trajectory"]["ATE_RMSE"]),
            "RTE": float(data["trajectory"]["RTE_RMSE"]),
            "RRE": float(data["trajectory"]["RRE_RMSE"]),
            "acc": float(data["pcd_after_icp"]["acc"]),
            "comp": float(data["pcd_after_icp"]["comp"]),
            "chamfer": float(data["pcd_after_icp"]["chamfer"]),
        }
    except Exception:
        return None

rows = []
for display_name, method_dir in methods:
    metrics = load_metrics(method_dir)
    if metrics is None:
        rows.append({
            "method": display_name,
            "status": "FAILED",
        })
    else:
        rows.append({
            "method": display_name,
            "status": "OK",
            **metrics,
        })

baseline = next((row for row in rows if row["method"] == "baseline" and row["status"] == "OK"), None)

best_method = "baseline"
best_metrics = baseline
if baseline is not None:
    candidates = [row for row in rows if row["method"] != "baseline" and row["status"] == "OK"]
    candidates.sort(key=lambda row: row["ATE"])
    filtered = []
    for row in candidates:
        if row["chamfer"] <= baseline["chamfer"] * 1.10:
            filtered.append(row)
    if filtered:
        top = filtered[0]
        if len(filtered) > 1 and abs(filtered[0]["ATE"] - filtered[1]["ATE"]) <= 0.03:
            top = min(filtered[:2], key=lambda row: row["chamfer"])
        if top["ATE"] < baseline["ATE"]:
            best_method = top["method"]
            best_metrics = top

summary = {
    "scene_id": scene_id,
    "rows": rows,
    "best_method": best_method,
    "best_metrics": best_metrics,
}
out_path = root / "round1_summary.json"
out_path.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(f"Saved summary to {out_path}")
PY
