# python vggt_long.py --image_dir /home/vuongho/workplace/mcgs-slam/data/100613/front


python vggt_long.py --image_dir data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_0.1/image/front --config configs/waymo.yaml

python multiview-vggt-long.py \
--image_dir data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_1.0/image \
--config configs/multiview-waymo.yaml


python multiview-vggt-long.py \
--image_dir data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_1.0/image_sampleby5 \
--config configs/multiview-waymo.yaml


python vggt-long-multiview.py \
  --image_dir data/waymo/183829460855609442/image \
  --config configs/multiview-waymo.yaml \
  --camera_order FRONT_LEFT,FRONT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT \
  --loop_camera FRONT \
  --traj_camera FRONT

python scripts/export_TALO.py --input_dir /home/vuongho/workplace/multiview-vggt-long/exps/data_waymo_4058410353286511411_image/2026-06-18-03-42-43 --output_dir /home/vuongho/workplace/multiview-vggt-long/exps/TALO/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_1.0_image_sampleby5-tps/2026-06-17-02-40-21


python eval_vis_pcd_traj.py \
  --GT Data/waymo/4058410353286511411 \
  --pred /home/vuongho/workplace/multiview-vggt-long/exps/TALO/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_1.0_image_sampleby5-tps/2026-06-17-02-40-21 \
  --eval_pcd \
  --eval_traj