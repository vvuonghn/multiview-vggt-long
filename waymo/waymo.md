# Run VGGT-Long on Waymo

This repo does not read Waymo `.tfrecord` files directly. Extract camera images first, then run `vggt_long.py` on the extracted image folder.




## 1. Find Segment 405841035

Find the full segment path:

```bash
gcloud storage ls "gs://waymo_open_dataset_v_1_4_3/individual_files/**/segment-405841035*.tfrecord"
```
gcloud storage ls "gs://waymo_open_dataset_v_1_4_3/individual_files/**/segment-6104545334635651714*.tfrecord"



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
python vggt_long.py --image_dir /home/vuongho/workplace/multiview-vggt-long/data/waymo/183829460855609442/image/SIDE_RIGHT --config configs/waymo.yaml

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

