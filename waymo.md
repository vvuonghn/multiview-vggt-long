# Run VGGT-Long on Waymo

This repo does not read Waymo `.tfrecord` files directly. Extract camera images first, then run `vggt_long.py` on the extracted image folder.

## 1. Find Segment 405841035

Find the full segment path:

```bash
gcloud storage ls "gs://waymo_open_dataset_v_1_4_3/individual_files/**/segment-405841035*.tfrecord"
```

The command should print a full path like:

```text
gs://waymo_open_dataset_v_1_4_3/individual_files/training/segment-405841035_FULL_NAME_with_camera_labels.tfrecord
```

After you have the full path, replace `FULL_SEGMENT_FILE.tfrecord` in the commands below with the actual filename.

## 2. Download The Segment

Example command format:

```bash
mkdir -p data/waymo_open_dataset_v_1_4_3/training&&gcloud storage cp gs://waymo_open_dataset_v_1_4_3/individual_files/training/FULL_SEGMENT_FILE.tfrecord data/waymo_open_dataset_v_1_4_3/training/
```

Check the file:

```bash
ls -lh data/waymo_open_dataset_v_1_4_3/training/FULL_SEGMENT_FILE.tfrecord
```

## 3. Create A Separate Waymo Extraction Env

Do not install TensorFlow or Waymo Open Dataset packages into the `vggt-long` env. They can downgrade packages such as `numpy`.

Run this only once:

```bash
conda create -n waymo-extract python=3.10 -y
```

```bash
conda activate waymo-extract&&pip install tensorflow==2.12.0 waymo-open-dataset-tf-2-12-0
```

## 4. Inspect The TFRecord

```bash
conda activate waymo-extract&&python scripts/inspect_waymo_tfrecord.py --tfrecord data/waymo_open_dataset_v_1_4_3/training/FULL_SEGMENT_FILE.tfrecord --max_frames 1
```

This shows frame count, available camera views, LiDAR streams, labels, and calibrations.

## 5. Extract All 5 Camera Views

The extraction output layout is:

```text
data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/front/
data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/front_left/
data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/front_right/
data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/side_left/
data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/side_right/
```

Run:

```bash
conda activate waymo-extract&&python scripts/extract_waymo_images.py --tfrecord data/waymo_open_dataset_v_1_4_3/training/FULL_SEGMENT_FILE.tfrecord --out_dir data/waymo_open_dataset_v_1_4_3/extract
```

Check FRONT images:

```bash
ls -lh data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/front | head
```

## 6. Run VGGT-Long On FRONT

```bash
conda activate vggt-long&&python vggt_long.py --image_dir data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/image/front --config configs/waymo.yaml
```

Outputs are saved under:

```text
exps/<image_dir_encoded>/<timestamp>/
```

Important output files:

```text
camera_poses.txt
intrinsic.txt
camera_poses.ply
pcd/combined_pcd.ply
sim3_opt_result.png
```

`sim3_opt_result.png` is only created when loop optimization runs. If no loop pairs are found, the run may still finish and save camera poses and point clouds.

## 7. Export Top-LiDAR GT Point Cloud

Full export:

```bash
conda activate waymo-extract&&python scripts/export_waymo_lidar_gt.py --tfrecord data/waymo_open_dataset_v_1_4_3/training/FULL_SEGMENT_FILE.tfrecord --out data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/lidar_gt/top_lidar_world.ply --laser TOP --voxel_size 0.05 --max_points 2000000
```

Faster debug export:

```bash
conda activate waymo-extract&&python scripts/export_waymo_lidar_gt.py --tfrecord data/waymo_open_dataset_v_1_4_3/training/FULL_SEGMENT_FILE.tfrecord --out data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/lidar_gt/top_lidar_world_debug.ply --laser TOP --frame_stride 20 --voxel_size 0.10 --max_points 100000
```

## 8. Evaluate A Finished VGGT-Long Run

Replace `EXP_DIR` with the output directory printed by `vggt_long.py`.

```bash
conda activate vggt-long&&python scripts/evaluate_pointcloud.py --pred EXP_DIR/pcd/combined_pcd.ply --gt data/waymo_open_dataset_v_1_4_3/extract/FULL_SEGMENT_FILE_WITHOUT_TFRECORD/lidar_gt/top_lidar_world.ply --out EXP_DIR/waymo_pointcloud_metrics.json
```

Metric meanings:

- `accuracy_pred_to_gt`: nearest-neighbor distance from predicted points to GT points.
- `completeness_gt_to_pred`: nearest-neighbor distance from GT points to predicted points.
- Lower mean/median/RMSE is better.
- `ratio_below_Xm` is the fraction of points within threshold `X` meters; higher is better.

Important: this is a reconstructed evaluation helper based on GitHub issue #33, not confirmed as the exact Table 3 protocol.

## Notes

- `vggt_long.py` only loads `.jpg` and `.png` files from `--image_dir`.
- Waymo raw camera data is stored in `.tfrecord`, so image extraction is required for this repo.
- Use `individual_files/` when downloading one segment. `archived_files/` contains larger grouped archives and is less convenient for single-segment tests.
- If `gcloud storage ls` returns permission errors, open the Waymo download page, sign in with the same Google account, and accept the dataset terms.
- If a command appears to split after `gcloud storage cp`, paste it as one line. The source `gs://...` and destination path must be part of the same command.

