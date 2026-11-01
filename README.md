<p align="center">
  <h1 align="center">VGGT-Long: Multi-camera Waymo and NuScenes Pipeline</h1>
  <p align="center">
    <a href="https://arxiv.org/abs/2507.16443">Paper</a> ·
    <a href="https://www.youtube.com/watch?v=xeRQGerAYOs">Video</a>
  </p>
</p>

This repository reconstructs long synchronized camera sequences with VGGT,
VGGT-Omega, Pi3, or MapAnything. The maintained benchmark pipeline supports
Waymo Open Dataset and NuScenes, performs trajectory and point-cloud
evaluation, and exports camera-pose visualizations.

The estimator never reads ground-truth camera poses or LiDAR. Ground truth is
used only by the evaluation and visualization commands.

## Installation

The reference environment uses Python 3.10, PyTorch 2.5.1, CUDA 11.8, and a
24 GiB GPU.

```bash
git clone <repository-url> multiview-vggt-long
cd multiview-vggt-long

conda create -n vggt-long python=3.10
conda activate vggt-long

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
bash scripts/download_weights.sh
```

To use VGGT-Omega, install its pinned source revision and gated checkpoint:

```bash
bash scripts/setup_vggt_omega.sh
```

The pure-Python Sim3 solver works without compiling the optional C++ modules.
A run needs substantial temporary disk space because chunk predictions are
stored on disk before fusion.

## Data

Both datasets must be converted to this scene layout:

```text
data/<dataset>/<scene>/
├── image/<camera>/*.{jpg,png}
├── cam2world/<camera>/*.txt
├── intrinsic/<camera>.txt
├── lidar/*.bin
└── points3d.ply
```

Images, poses, and LiDAR frames must use matching, lexicographically sortable
names. `cam2world` and `points3d.ply` are evaluation-only.

### Waymo

1. Accept the Waymo Open Dataset terms and install/authenticate the Google
   Cloud CLI.
2. Download the required camera-label TFRecords from the
   [Waymo Open Dataset v1.4.3 bucket](https://console.cloud.google.com/storage/browser/waymo_open_dataset_v_1_4_3/individual_files).
3. Extract them to the repository layout.

The Waymo TensorFlow wheel has strict dependency pins, so use a separate data
conversion environment. Reconstruction still runs in `vggt-long`:

```bash
conda create -n waymo-extract python=3.10
conda activate waymo-extract
pip install waymo-open-dataset-tf-2-12-0==1.6.7 Pillow tqdm
```

Example for the development sequence:

```bash
mkdir -p data/waymo-raw

gcloud storage cp \
  "gs://waymo_open_dataset_v_1_4_3/individual_files/training/segment-3461811179177118163*_with_camera_labels.tfrecord" \
  data/waymo-raw/

python process_data/extract_waymo_multi-cpus_TALO.py \
  --data_root data/waymo-raw \
  --target_dir data/waymo \
  --workers 12 \
  --tf_threads 1 \
  --sky_masks_source_dir ""
```

Use `--scene_indices` when the raw directory contains more TFRecords than you
want to convert. The maintained Waymo benchmark sequences are listed in
[AGENTS.md](./AGENTS.md).

### NuScenes

1. Create a NuScenes account, accept its terms, and download the trainval
   metadata and all trainval sensor blobs from the
   [official NuScenes download page](https://www.nuscenes.org/nuscenes#download).
2. Extract the archives into one NuScenes dataroot; it must contain
   `v1.0-trainval/`, `samples/`, `sweeps/`, and `maps/`.
3. Install the devkit and run the included converter.

```bash
pip install nuscenes-devkit

python process_data/extract_nuscenes_TALO.py \
  --data-root /path/to/nuscenes \
  --target-dir data/nuscenes \
  --version v1.0-trainval \
  --scenes scene-0003 scene-0012 scene-0013 scene-0036 \
           scene-0039 scene-0092 scene-0094
```

The converter writes synchronized six-camera keyframes, camera intrinsics,
evaluation poses, world-frame LiDAR, `GT_points.npz`, and `points3d.ply`.

## Run, evaluate, and visualize one scene

`run_single.sh` performs the complete workflow without deleting
artifacts:

1. reconstruct the scene;
2. save poses, intrinsics, and the fused point cloud;
3. compute ATE, RTE, RRE, accuracy, completeness, and Chamfer;
4. save trajectory plots and PLY meshes;
5. copy the all-camera pose result into `tools/campose/Pose`.

Each dataset/model pair uses its own final configuration. The dataset runners
do not select a model or reuse metrics from the other dataset.

### Waymo example

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHON_BIN=python \
bash run_single.sh waymo 3461811179177118163 VGGT
```

### NuScenes example

Run NuScenes with its own dataset-specific configuration:

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHON_BIN=python \
bash run_single.sh nuscenes scene-0012 VGGT
```

Supported model names are `VGGT`, `VGGT-Omega`, `Pi3`, and `Map`.
The script selects the corresponding final dataset-specific config. Override
paths or a config without editing the script:

```bash
DATA_ROOT=/datasets/waymo \
OUTPUT_ROOT=/results/waymo \
POSE_OUTPUT_ROOT=/results/camera-poses \
CONFIG=configs/tuning/joint-visual-waymo-pose-refusion.yaml \
bash run_single.sh waymo 4058410353286511411 VGGT
```

Waymo/VGGT defaults to `configs/one-stage-overlap-final.yaml`, which directly
optimizes chunk Sim(3), body poses, and the shared rig from overlap factors.
The rejected robust pairwise-Sim(3)-factor ablation is retained at
`configs/tuning/one-stage-overlap-sim3-factor.yaml`. Runs produce only the final
`eval_metrics.json`; set `EVAL_SIM3_BASELINE=1` only for legacy staged configs
when a separate diagnostic Sim(3) evaluation is explicitly wanted.

A completed run contains:

```text
exps/waymo-multiview/runs/VGGT/<scene>/
├── camera_poses.txt
├── camera_poses_all_views.txt
├── intrinsic_all_views.txt
├── eval_metrics.json
├── eval_traj.png
├── eval_traj.ply
└── pcd/combined_pcd.ply

tools/campose/Pose/waymo/<scene>/VGGT/
├── camera_poses_all_views.txt
├── intrinsic_all_views.txt
├── eval.json
├── pose_vs_GT_mesh.ply
└── trajectory_heatmap_2d.png
```

For example, the requested Waymo visualization is saved as:

```text
tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega/pose_vs_GT_mesh.ply
```

Set `RUN_OUTPUT_DIR` to evaluate and visualize an existing reconstruction.
The runner reuses a completed reconstruction and existing metrics. It refuses
to silently overwrite an incomplete output directory.

## Dataset runners

The four execution entrypoints have distinct responsibilities:

- `run_single.sh`: one dataset, scene, and model.
- `run_waymo.sh`: all requested Waymo scenes and models.
- `run_nuscenes.sh`: all requested NuScenes scenes and models.
- `run_all.sh`: all requested models on Waymo, followed by the same models on
  NuScenes.

Run one complete dataset independently with environment filters:

```bash
MODELS="VGGT VGGT-Omega" \
WAYMO_SCENES="3461811179177118163 4058410353286511411" \
bash run_waymo.sh

NUSCENES_MODELS="VGGT" \
NUSCENES_SCENES="scene-0003 scene-0012" \
bash run_nuscenes.sh
```

## Full two-dataset benchmark

The full runner completes Waymo first and then runs every requested model on
NuScenes. Results are independent: each model uses the final configuration for
the current dataset, and no winner or baseline result is required.

```bash
PYTHON_BIN=python \
CUDA_VISIBLE_DEVICES=0 \
MODELS="VGGT VGGT-Omega Pi3 Map" \
WAYMO_DATA_ROOT=data/waymo \
NUSCENES_DATA_ROOT=data/nuscenes \
bash run_all.sh
```

Optional controls:

```bash
WAYMO_SCENES="3461811179177118163 4058410353286511411"
NUSCENES_SCENES="scene-0003 scene-0012"
WAYMO_OUTPUT_ROOT=/results/waymo
NUSCENES_OUTPUT_ROOT=/results/nuscenes
POSE_OUTPUT_ROOT=/results/camera-poses
```

The runner retains reconstruction, evaluation, and visualization artifacts.
It does not delete incomplete runs.

For metrics-only benchmarks, set `JSON_ONLY=1`. After successful evaluation,
each scene directory is pruned to `eval_metrics.json` and, when available,
`sim3_eval_metrics.json`. Completed JSON-only scenes are safely reused when the
runner is resumed.

## Standalone evaluation

Use this when a reconstruction already exists:

```bash
python eval/eval_waymo.py \
  --GT data/waymo/3461811179177118163 \
  --pred exps/waymo-multiview/runs/VGGT/3461811179177118163 \
  --report_dir exps/waymo-multiview/runs/VGGT/3461811179177118163 \
  --config configs/tuning/joint-visual-waymo-pose-refusion.yaml \
  --camera_order FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT \
  --traj_camera FRONT \
  --eval_pcd --eval_traj --eval_all_cameras
```

The evaluator writes `eval_metrics.json`, `eval_traj.png`, and
`eval_traj.ply`. See `python eval/eval_waymo.py --help` for NuScenes
camera overrides and other options.

## Standalone camera-pose visualization

```bash
python tools/campose/export_pose_tree.py \
  --pose-path tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega/camera_poses_all_views.txt \
  --gt-dir data/waymo/4058410353286511411 \
  --intrinsics-dir tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega

python tools/campose/plot_pose_tree_2d.py \
  --pose-path tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega/camera_poses_all_views.txt \
  --gt-dir data/waymo/4058410353286511411 \
  --show-cameras
```

The PLY contains the Sim3-aligned predicted trajectory, GT trajectory, and
colored frustums for every camera. Alignment is visualization-only.

## Tests

```bash
python -m pytest -q
bash -n run_single.sh run_waymo.sh run_nuscenes.sh run_all.sh
```

## Citation

```bibtex
@misc{deng2025vggtlongchunkitloop,
  title={VGGT-Long: Chunk it, Loop it, Align it -- Pushing VGGT's Limits on Kilometer-scale Long RGB Sequences},
  author={Kai Deng and Zexin Ti and Jiawei Xu and Jian Yang and Jin Xie},
  year={2025},
  eprint={2507.16443},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## License

This codebase follows the upstream VGGT license. See [LICENSE.txt](./LICENSE.txt)
and the license terms of each optional foundation model before use.
