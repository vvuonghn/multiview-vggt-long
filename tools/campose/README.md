# Camera-pose visualization

Run these commands from the repository root. The end-to-end runner creates
both visualizations automatically:

```bash
bash run_single.sh waymo 4058410353286511411 VGGT-Omega
```

Outputs are grouped as:

```text
tools/campose/Pose/<dataset>/<scene>/<method>/
├── camera_poses_all_views.txt
├── intrinsic_all_views.txt
├── eval.json
├── pose_vs_GT_mesh.ply
└── trajectory_heatmap_2d.png
```

To export one 3D mesh manually:

```bash
python tools/campose/export_pose_tree.py \
  --pose-path tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega/camera_poses_all_views.txt \
  --gt-dir data/waymo/4058410353286511411 \
  --intrinsics-dir tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega \
  --step 5
```

The predicted trajectory is black, the GT trajectory is green, and each
camera has a fixed frustum color. Prediction is Sim3-aligned to GT only for
evaluation and display.

To render the 2D trajectory/error heatmap:

```bash
python tools/campose/plot_pose_tree_2d.py \
  --pose-path tools/campose/Pose/waymo/4058410353286511411/VGGT-Omega/camera_poses_all_views.txt \
  --gt-dir data/waymo/4058410353286511411 \
  --show-cameras \
  --camera-step 2
```

Use `--help` on either command for mesh scale, sampling, view-angle, and
output controls. Omitting `--pose-path` scans the whole pose tree using the
default repository-relative Waymo and NuScenes data roots.
