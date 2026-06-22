#!/usr/bin/env bash
set -e

# Edit these paths on the server if needed.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GCS_ROOT="gs://waymo_open_dataset_v_1_4_3/individual_files"
DOWNLOAD_DIR="data/waymo_open_dataset_v_1_4_3/training"
OUTPUT_DIR="data/waymo"
WORKERS=96
TF_THREADS=1

if ! command -v gcloud >/dev/null 2>&1; then
    echo "Cannot find gcloud. Please install Google Cloud CLI, then run again."
    exit 1
fi

cd "${REPO_ROOT}"

scene_ls=(
    183829460855609442
    3156155872654629090
    3461811179177118163
    4058410353286511411
    5200186706748209867
    6104545334635651714
    16345319168590318167
)

mkdir -p "${DOWNLOAD_DIR}" "${OUTPUT_DIR}"

for scene_id in "${scene_ls[@]}"; do
    echo "==> Finding scene ${scene_id}"
    tfrecord_path=$(gcloud storage ls "${GCS_ROOT}/**/segment-${scene_id}*.tfrecord" | head -n 1)

    if [ -z "${tfrecord_path}" ]; then
        echo "Cannot find scene ${scene_id}"
        exit 1
    fi

    filename=$(basename "${tfrecord_path}")
    if [ -f "${DOWNLOAD_DIR}/${filename}" ]; then
        echo "Skip existing: ${DOWNLOAD_DIR}/${filename}"
    else
        echo "==> Downloading ${tfrecord_path}"
        gcloud storage cp "${tfrecord_path}" "${DOWNLOAD_DIR}/"
    fi
done

echo "==> Extracting Waymo data"
python process_data/extract_waymo_multi-cpus_TALO.py \
    --data_root "${DOWNLOAD_DIR}" \
    --target_dir "${OUTPUT_DIR}" \
    --workers "${WORKERS}" \
    --tf_threads "${TF_THREADS}"

echo "Done"
