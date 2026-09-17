# Camera-pose visualization

Thư mục này có hai script:

- `export_pose_tree.py`: tạo mesh PLY gồm trajectory dự đoán, trajectory GT và
  camera frustum 3D.
- `plot_pose_tree_2d.py`: tạo biểu đồ trajectory 2D, heatmap sai số vị trí và
  hướng nhìn của các camera.

Chạy các lệnh bên dưới từ thư mục gốc của repository.

## Cài đặt

Repository hiện có sẵn các dependency trong environment `vggt-long`:

```bash
source /home/dal812658/work/env/vggt-long/bin/activate
```

Hoặc cài vào Python environment đang sử dụng:

```bash
pip install numpy matplotlib plyfile
```

Dữ liệu pose được sắp xếp theo cấu trúc:

```text
tools/campose/Pose/<dataset>/<scene>/<method>/camera_poses_all_views.txt
```

`dataset` phải là `waymo` hoặc `nuscenes`.

## Xuất mesh PLY 3D

Xuất một pose file:

```bash
python tools/campose/export_pose_tree.py \
  --pose-path tools/campose/Pose/nuscenes/scene-0013/Ours-VGGT/camera_poses_all_views.txt \
  --step 5
```

Output:

```text
tools/campose/Pose/nuscenes/scene-0013/Ours-VGGT/pose_vs_GT_mesh.ply
```

Xuất hàng loạt cho NuScenes:

```bash
python tools/campose/export_pose_tree.py \
  --dataset nuscenes \
  --method-prefix Ours-VGGT \
  --step 5
```

Các tham số chính:

- `--step 5`: cứ 5 frame vẽ một bộ camera.
- `--frustum-length 3.5`: chiều dài camera frustum.
- `--camera-radius 0.15`: độ dày cạnh frustum.
- `--trajectory-radius 0.10`: độ dày trajectory.
- `--body-radius 0.18`: bán kính marker tại tâm camera rig.

Trong mesh, trajectory dự đoán có màu đen và trajectory GT có màu xanh lá.
Prediction được Sim3-align với GT bằng trajectory của camera trước chỉ để trực
quan hóa.

## Vẽ trajectory heatmap 2D

Vẽ trajectory cơ bản:

```bash
python tools/campose/plot_pose_tree_2d.py \
  --pose-path tools/campose/Pose/nuscenes/scene-0013/Ours-VGGT/camera_poses_all_views.txt \
  --angle-deg 200
```

Vẽ thêm hướng nhìn của toàn bộ camera:

```bash
python tools/campose/plot_pose_tree_2d.py \
  --pose-path tools/campose/Pose/nuscenes/scene-0013/Ours-VGGT/camera_poses_all_views.txt \
  --angle-deg 200 \
  --show-cameras \
  --camera-step 2 \
  --camera-arrow-length 6 \
  --dpi 220
```

Output:

```text
tools/campose/Pose/nuscenes/scene-0013/Ours-VGGT/trajectory_heatmap_2d.png
```

Các tham số chính:

- `--angle-deg`: góc xoay của hình; góc dương xoay ngược chiều kim đồng hồ.
- `--show-cameras`: vẽ hướng nhìn `+Z` của mỗi camera.
- `--camera-step`: khoảng cách frame giữa các bộ mũi tên.
- `--camera-arrow-length`: chiều dài mũi tên.
- `--dpi`: độ phân giải ảnh.

Không truyền `--pose-path` thì script sẽ xử lý tất cả pose file bên dưới
`tools/campose/Pose/`.
