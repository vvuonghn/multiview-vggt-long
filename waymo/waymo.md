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
mkdir -p data/waymo_open_dataset_v_1_4_3/training 
gcloud storage cp gs://waymo_open_dataset_v_1_4_3/individual_files/training/segment-4058410353286511411_3980_000_4000_000_with_camera_labels.tfrecord data/waymo_open_dataset_v_1_4_3/training/
```



## 3. Inspect The TFRecord

```bash
conda activate waymo-extract

#single CPU
python waymo/extract_data.py \
data/waymo_open_dataset_v_1_4_3/training/segment-4058410353286511411_3980_000_4000_000_with_camera_labels.tfrecord \
data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_1cpu --downsample_ratio 0.1 --first_frame 0 --last_frame -1 --use_color

# multi CPUs
python waymo/extract_data_cpu.py \
data/waymo_open_dataset_v_1_4_3/training/segment-4058410353286511411_3980_000_4000_000_with_camera_labels.tfrecord \
data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1 \
--downsample_ratio 0.1 \
--first_frame 0 \
--last_frame -1 \
--use_color \
--num_workers 96 \
--tf_threads 1

```



## 4. Run VGGT-Long On FRONT

```bash
python vggt_long.py --image_dir data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411/image/front --config configs/waymo.yaml

bash waymo/run.sh
```

## 5. Validation

```bash


python waymo/icp_alignment_acc_comp.py \
    --source exps/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_0.1_image_front/2026-06-12-22-16-53/pcd/combined_pcd.ply \
    --target data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1/points3d_front.ply \
    --source-poses exps/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_0.1_image_front/2026-06-12-22-16-53/camera_poses.txt \
    --target-poses data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1/cameras_front.npz \
    --voxel-size 0.005 --max-distance 100

```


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

