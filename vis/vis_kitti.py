#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
CAMERA_LABELS = {
    "image_2": "left",
    "image_3": "right",
}


def parse_camera_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def image_files_by_stem(camera_dir: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for ext in IMAGE_EXTENSIONS:
        for path in camera_dir.glob(f"*{ext}"):
            out[path.stem] = path
    return dict(sorted(out.items()))


def load_image_tracks(image_dir: Path, cameras: List[str]) -> Tuple[List[str], Dict[str, Dict[str, Path]]]:
    tracks = {}
    common_stems = None
    for camera in cameras:
        camera_dir = image_dir / camera
        if not camera_dir.is_dir():
            raise FileNotFoundError(f"Missing KITTI camera directory: {camera_dir}")
        files = image_files_by_stem(camera_dir)
        if not files:
            raise FileNotFoundError(f"No images found in {camera_dir}")
        tracks[camera] = files
        stems = set(files.keys())
        common_stems = stems if common_stems is None else common_stems & stems
    stems_sorted = sorted(common_stems or [])
    if not stems_sorted:
        raise RuntimeError(f"No common image timestamps across cameras {cameras}")
    return stems_sorted, tracks


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def resize_fit(image: np.ndarray, size: Tuple[int, int], bg: Tuple[int, int, int] = (245, 245, 245)) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), bg, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def put_label(image: np.ndarray, text: str, org: Tuple[int, int], scale: float = 0.7) -> None:
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    pad = 8
    overlay = image.copy()
    cv2.rectangle(overlay, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
    cv2.putText(image, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def load_txt_poses(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != 16:
        raise ValueError(f"Expected 16 columns in {path}, got {data.shape}")
    return data.reshape(-1, 4, 4)


def load_pred_poses(pred_dir: Path, cameras: List[str]) -> Dict[str, np.ndarray]:
    all_views = pred_dir / "camera_poses_all_views.txt"
    if all_views.exists():
        poses = load_txt_poses(all_views)
        if poses.shape[0] % len(cameras) != 0:
            raise ValueError(f"{all_views} has {poses.shape[0]} poses, not divisible by {len(cameras)} cameras")
        frame_count = poses.shape[0] // len(cameras)
        return {
            camera: poses[np.arange(frame_count) * len(cameras) + camera_idx]
            for camera_idx, camera in enumerate(cameras)
        }

    traj_path = pred_dir / "camera_poses.txt"
    if not traj_path.exists():
        raise FileNotFoundError(f"Could not find {all_views} or {traj_path}")
    poses = load_txt_poses(traj_path)
    return {cameras[0]: poses}


def normalize_xy(points: np.ndarray, size: Tuple[int, int], margin: int = 28) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = size
    finite = np.isfinite(points).all(axis=1)
    pts = points[finite]
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.array([1.0, 1.0]), np.array([0.0, 0.0])
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = np.maximum(maxs - mins, 1e-6)
    scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
    xy = np.empty((len(points), 2), dtype=np.float64)
    xy[:, 0] = (points[:, 0] - mins[0]) * scale + margin
    xy[:, 1] = height - ((points[:, 1] - mins[1]) * scale + margin)
    return np.round(xy).astype(np.int32), mins, np.array([scale, scale])


def draw_trajectory_panel(poses_by_camera: Dict[str, np.ndarray], frame_idx: int, size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    panel = np.full((height, width, 3), 250, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (210, 214, 220), 1)

    points = []
    for poses in poses_by_camera.values():
        centers = poses[:, :3, 3]
        points.append(np.stack([centers[:, 0], centers[:, 2]], axis=1))
    all_points = np.concatenate(points, axis=0)
    all_xy, mins, scale = normalize_xy(all_points, (width, height), margin=34)

    offset = 0
    colors = [(40, 100, 230), (40, 170, 80), (200, 80, 60), (150, 80, 180)]
    for cam_idx, (camera, poses) in enumerate(poses_by_camera.items()):
        centers = poses[:, :3, 3]
        pts = np.stack([centers[:, 0], centers[:, 2]], axis=1)
        count = len(pts)
        xy = all_xy[offset : offset + count]
        offset += count
        color = colors[cam_idx % len(colors)]
        for i in range(1, count):
            cv2.line(panel, tuple(xy[i - 1]), tuple(xy[i]), color, 2, cv2.LINE_AA)
        idx = min(frame_idx, count - 1)
        if count > 0:
            cv2.circle(panel, tuple(xy[idx]), 6, color, -1, cv2.LINE_AA)
            cv2.circle(panel, tuple(xy[0]), 4, (40, 40, 40), -1, cv2.LINE_AA)
        label = CAMERA_LABELS.get(camera, camera)
        cv2.putText(panel, label, (18, 30 + cam_idx * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    cv2.putText(panel, "trajectory", (18, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 34, 40), 2, cv2.LINE_AA)
    return panel


def try_load_ply(path: Path, max_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        from plyfile import PlyData
    except ImportError:
        print("[vis_kitti] plyfile is not installed; skipping point-cloud panel.")
        return None

    ply = PlyData.read(path)
    vertex = ply["vertex"]
    points = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32)
    names = vertex.data.dtype.names
    if all(name in names for name in ("red", "green", "blue")):
        colors = np.column_stack([vertex["red"], vertex["green"], vertex["blue"]]).astype(np.uint8)
    else:
        colors = np.full((len(points), 3), 90, dtype=np.uint8)
    # PLY stores RGB, while OpenCV drawing/video buffers are BGR.
    colors = colors[:, ::-1]
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    colors = colors[finite]
    if max_points > 0 and len(points) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(points), size=max_points, replace=False)
        points = points[idx]
        colors = colors[idx]
    return points, colors


def open_video_writer(out_path: Path, fps: float, size: Tuple[int, int]) -> cv2.VideoWriter:
    suffix = out_path.suffix.lower()
    codec_candidates = ["avc1", "H264", "mp4v"] if suffix == ".mp4" else ["MJPG", "XVID"]
    for codec in codec_candidates:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            print(f"[vis_kitti] using video codec {codec}")
            return writer
        writer.release()
    raise RuntimeError(f"Could not open video writer for {out_path}")


def draw_pointcloud_topdown(points: np.ndarray, colors: np.ndarray, poses: np.ndarray, frame_idx: int, size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    panel = np.full((height, width, 3), 250, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (210, 214, 220), 1)

    pts_xz = np.stack([points[:, 0], points[:, 2]], axis=1)
    traj_xz = np.stack([poses[:, 0, 3], poses[:, 2, 3]], axis=1)
    all_xz = np.concatenate([pts_xz, traj_xz], axis=0)
    all_xy, _, _ = normalize_xy(all_xz, (width, height), margin=26)
    pc_xy = all_xy[: len(pts_xz)]
    traj_xy = all_xy[len(pts_xz) :]

    valid = (
        (pc_xy[:, 0] >= 0)
        & (pc_xy[:, 0] < width)
        & (pc_xy[:, 1] >= 0)
        & (pc_xy[:, 1] < height)
    )
    pc_xy = pc_xy[valid]
    pc_colors = colors[valid]
    panel[pc_xy[:, 1], pc_xy[:, 0]] = pc_colors

    for i in range(1, len(traj_xy)):
        cv2.line(panel, tuple(traj_xy[i - 1]), tuple(traj_xy[i]), (20, 20, 20), 2, cv2.LINE_AA)
    if len(traj_xy):
        idx = min(frame_idx, len(traj_xy) - 1)
        cv2.circle(panel, tuple(traj_xy[idx]), 6, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(panel, "reconstruction top-down", (18, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 34, 40), 2, cv2.LINE_AA)
    return panel


def make_frame(
    frame_idx: int,
    total_frames: int,
    stem: str | None,
    tracks: Dict[str, Dict[str, Path]] | None,
    cameras: List[str],
    poses_by_camera: Dict[str, np.ndarray],
    pointcloud: Tuple[np.ndarray, np.ndarray] | None,
    width: int,
    height: int,
) -> np.ndarray:
    pad = 16
    canvas = np.full((height, width, 3), 236, dtype=np.uint8)

    if tracks is not None and stem is not None:
        top_h = int(height * 0.57)
        tile_w = (width - 3 * pad) // 2
        tile_h = top_h - 2 * pad
        for idx, camera in enumerate(cameras[:2]):
            image = read_bgr(tracks[camera][stem])
            tile = resize_fit(image, (tile_w, tile_h), bg=(20, 24, 30))
            x = pad + idx * (tile_w + pad)
            y = pad
            canvas[y : y + tile_h, x : x + tile_w] = tile
            put_label(canvas, CAMERA_LABELS.get(camera, camera), (x + 14, y + 32))

        bottom_y = top_h
        bottom_h = height - top_h - pad
    else:
        bottom_y = pad
        bottom_h = height - 2 * pad

    panel_w = (width - 3 * pad) // 2
    traj_panel = draw_trajectory_panel(poses_by_camera, frame_idx, (panel_w, bottom_h))
    canvas[bottom_y : bottom_y + bottom_h, pad : pad + panel_w] = traj_panel

    if pointcloud is not None:
        ref_camera = cameras[0]
        pc_panel = draw_pointcloud_topdown(
            pointcloud[0],
            pointcloud[1],
            poses_by_camera[ref_camera],
            frame_idx,
            (panel_w, bottom_h),
        )
    else:
        pc_panel = np.full((bottom_h, panel_w, 3), 250, dtype=np.uint8)
        cv2.rectangle(pc_panel, (0, 0), (panel_w - 1, bottom_h - 1), (210, 214, 220), 1)
        cv2.putText(pc_panel, "point cloud unavailable", (18, bottom_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (70, 74, 80), 2, cv2.LINE_AA)
    canvas[bottom_y : bottom_y + bottom_h, 2 * pad + panel_w : 2 * pad + 2 * panel_w] = pc_panel

    put_label(canvas, f"frame {frame_idx + 1:04d} / {total_frames:04d}", (pad + 8, height - 22), scale=0.62)
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a KITTI multiview reconstruction summary video.")
    parser.add_argument("--image_dir", type=Path, default=None, help="Optional KITTI sequence directory for rendering camera-image panels.")
    parser.add_argument("--pred", type=Path, required=True, help="VGGT-Long run output directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 path. Defaults to <pred>/kitti_multiview.mp4.")
    parser.add_argument("--cameras", default="image_2,image_3", help="Comma-separated KITTI camera folders.")
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--max-frames", type=int, default=0, help="Limit rendered frames. <=0 renders all common timestamps.")
    parser.add_argument("--max-points", type=int, default=250000, help="Max PLY points for top-down panel. <=0 keeps all points.")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cameras = parse_camera_list(args.cameras)
    if len(cameras) < 2:
        raise ValueError("--cameras should include at least left and right camera folders")

    stems = None
    tracks = None
    if args.image_dir is not None:
        stems, tracks = load_image_tracks(args.image_dir, cameras)
    poses_by_camera = load_pred_poses(args.pred, cameras)
    frame_count = min(len(poses) for poses in poses_by_camera.values())
    if stems is not None:
        frame_count = min(frame_count, len(stems))
    if args.max_frames > 0:
        frame_count = min(frame_count, args.max_frames)
    if frame_count <= 0:
        raise RuntimeError("No frames to render")

    ply_path = args.pred / "pcd" / "combined_pcd.ply"
    pointcloud = try_load_ply(ply_path, args.max_points, args.seed)
    if pointcloud is None:
        print(f"[vis_kitti] Skipping point-cloud panel; missing or unreadable {ply_path}")
    else:
        print(f"[vis_kitti] Loaded {len(pointcloud[0])} sampled points from {ply_path}")

    out_path = args.out or (args.pred / "kitti_multiview.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = open_video_writer(out_path, args.fps, (args.width, args.height))

    for frame_idx in range(frame_count):
        frame = make_frame(
            frame_idx,
            frame_count,
            stems[frame_idx] if stems is not None else None,
            tracks,
            cameras,
            poses_by_camera,
            pointcloud,
            args.width,
            args.height,
        )
        writer.write(np.ascontiguousarray(frame))
        if frame_idx == 0 or (frame_idx + 1) % 50 == 0 or frame_idx + 1 == frame_count:
            print(f"[vis_kitti] rendered {frame_idx + 1}/{frame_count}")
    writer.release()
    print(f"[vis_kitti] saved {out_path}")


if __name__ == "__main__":
    main()
