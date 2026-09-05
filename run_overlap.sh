#!/usr/bin/env bash
set -euo pipefail

# Run the continuous chunking pipeline inherited from
# feature/main-waymo-nuscenes, with test-time scene optimization enabled by
# configs/multiview-waymo.yaml.
#
#   CUDA_VISIBLE_DEVICES=1 \
#   DATA_ROOT=/path/to/waymo \
#   NUSCENES_DATA_ROOT=/path/to/nuscenes \
#   bash run_overlap.sh

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_root}"

echo "========== Waymo: continuous baseline + TSO =========="
bash run.bash

echo "========== nuScenes: continuous baseline + TSO =========="
bash run_nuscenes.sh

echo "========== All continuous + TSO experiments completed =========="


if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "Cancelling Slurm job ${SLURM_JOB_ID}"
    scancel "${SLURM_JOB_ID}"
fi