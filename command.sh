# run full

EXP_NAME=reproduce-3models-2026-10-11

CUDA_VISIBLE_DEVICES=0 \
PYTHON_BIN=/home/dal812658/work/env/vggt-long/bin/python \
MODELS="VGGT VGGT-Omega Pi3" \
WAYMO_DATA_ROOT=data/waymo \
NUSCENES_DATA_ROOT=data/nuscenes \
WAYMO_OUTPUT_ROOT="exps/waymo-multiview/${EXP_NAME}" \
NUSCENES_OUTPUT_ROOT="exps/nuscenes-multiview/${EXP_NAME}" \
POSE_OUTPUT_ROOT="tools/campose/Pose-${EXP_NAME}" \
bash run_all.sh