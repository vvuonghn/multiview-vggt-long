bây giờ mình muốn so sánh quá trình tạo ra ground truth và quá trình tính score của 2 source code. bạn không cần qua tâm bước chạy model cho 3d reconstruction, mình chỉ muốn so sánh cách tạo ra ground truth và tính score giữa 2 method, để kết luận răng là khi mình muốn dùng kết quả của model multiview-vggt-long để so sánh với TALO thì làm sao để so sánh cho công bằng, chung 1 method so sánh


 
1. code multiview-vggt-long /home/vuongho/workplace/multiview-vggt-long

step 1: generate groundtruth

python waymo/extract_data_cpu.py \
data/waymo_open_dataset_v_1_4_3/training/segment-4058410353286511411_3980_000_4000_000_with_camera_labels.tfrecord \
data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1 \
--downsample_ratio 0.1 \
--first_frame 0 \
--last_frame -1 \
--use_color \
--num_workers 96 \
--tf_threads 1

step 2: validation

python waymo/icp_alignment_acc_comp.py \
    --source exps/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_0.1_image_front/2026-06-12-22-16-53/pcd/combined_pcd.ply \
    --target data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1/points3d_front.ply \
    --source-poses exps/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_0.1_image_front/2026-06-12-22-16-53/camera_poses.txt \
    --target-poses data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1/cameras_front.npz \
    --voxel-size 0.005 --max-distance 100

2. code TALO /home/vuongho/workplace/TALO

step 1: generate groundtruth
python dataset/extract_waymo.py \
  --data_root /home/vuongho/workplace/dataset/waymo_open_dataset_v_1_4_3 \
  --target_dir Data/waymo


step 2: validation
python eval_vis_pcd_traj.py \
  --GT Data/waymo/4058410353286511411 \
  --pred Save/waymo/4058410353286511411/VGGT-60-tps \
  --eval_pcd \
  --eval_traj



Câu hỏi đặt ra: nếu muốn so sánh công bằng giữa method 1 và 2 thì phải làm sao, đưa ra những giải pháp?