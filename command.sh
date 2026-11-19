#!/usr/bin/env bash
set -euo pipefail

# Run the fixed Waymo evaluation set with all four foundation models. Each
# backbone uses its own strict streaming one-stage configuration. Completed
# eval_metrics.json files are reused, and large reconstruction artifacts are
# pruned after evaluation.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

python_bin="${PYTHON_BIN:-/home/dal812658/work/env/vggt-long/bin/python}"
gpu_ids="${CUDA_VISIBLE_DEVICES:-0}"
output_root="${WAYMO_OUTPUT_ROOT:-exps/waymo-multiview/one-stage-four-foundations}"

models=(
  VGGT
  VGGT-Omega
  Pi3
  Map
)
configs=(
  configs/one-stage-strict-waymo-best.yaml
  configs/one-stage-strict-waymo-vggt-omega.yaml
  configs/one-stage-strict-waymo-pi3.yaml
  configs/one-stage-strict-waymo-map.yaml
)

for index in "${!models[@]}"; do
  model="${models[index]}"
  config="${configs[index]}"
  echo "[four-foundations] model=${model} config=${config}"
  CUDA_VISIBLE_DEVICES="${gpu_ids}" \
  PYTHON_BIN="${python_bin}" \
  MODELS="${model}" \
  CONFIG="${config}" \
  JSON_ONLY=1 \
  WAYMO_OUTPUT_ROOT="${output_root}" \
    bash run_waymo.sh
done

echo "[four-foundations] complete"
echo "Metrics: ${output_root}/<MODEL>/<SCENE>/eval_metrics.json"
echo "Summaries: ${output_root}/<MODEL>/summary.json"
