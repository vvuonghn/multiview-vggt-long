#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
CAMERA_LABELS = {
    "image_2": "left",
    "image_3": "right",
}
DEFAULT_PC_CAMERA_OFFSET = (0.0, 0.0, 0.0)
DEFAULT_PC_FOV_SCALE = 1.0
DEFAULT_MAX_POINTS = 1_000_000
DEFAULT_MAX_DEPTH = 90.0
DEFAULT_POINT_RADIUS = 1
PROJECTION_BATCH_SIZE = 2_000_000


_WORKER_CTX = None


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
    if data.shape[1] == 16:
        return data.reshape(-1, 4, 4)
    if data.shape[1] == 12:
        poses = data.reshape(-1, 3, 4)
        out = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], len(poses), axis=0)
        out[:, :3, :] = poses
        return out
    raise ValueError(f"Expected 12 or 16 columns in {path}, got {data.shape}")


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


def load_txt_intrinsics(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != 4:
        raise ValueError(f"Expected 4 columns in {path}, got {data.shape}")
    return data


def intrinsic4_to_matrix(values: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = np.asarray(values, dtype=np.float64).reshape(4)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def load_pred_intrinsics(pred_dir: Path, cameras: List[str], frame_count: int) -> Dict[str, np.ndarray]:
    all_views = pred_dir / "intrinsic_all_views.txt"
    if all_views.exists():
        intrinsics = load_txt_intrinsics(all_views)
        if intrinsics.shape[0] % len(cameras) != 0:
            raise ValueError(f"{all_views} has {intrinsics.shape[0]} rows, not divisible by {len(cameras)} cameras")
        available_frames = intrinsics.shape[0] // len(cameras)
        count = min(frame_count, available_frames)
        return {
            camera: intrinsics[np.arange(count) * len(cameras) + camera_idx]
            for camera_idx, camera in enumerate(cameras)
        }

    traj_path = pred_dir / "intrinsic.txt"
    if traj_path.exists():
        intrinsics = load_txt_intrinsics(traj_path)
        return {cameras[0]: intrinsics[:frame_count]}

    print("[vis_kitti] intrinsic files missing; using synthetic point-cloud camera intrinsics.")
    return {}


def load_gt_poses(gt_poses_dir: Path, sequence: str) -> np.ndarray | None:
    pose_path = gt_poses_dir / f"{sequence}.txt"
    if not pose_path.exists():
        print(f"[vis_kitti] GT pose file not found: {pose_path}")
        return None
    poses = load_txt_poses(pose_path)
    if len(poses) == 0:
        print(f"[vis_kitti] GT pose file is empty: {pose_path}")
        return None
    return poses


def average_rotation(rotation_a: np.ndarray, rotation_b: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rotation_a + rotation_b)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("umeyama_similarity expects two arrays with shape (N, 3)")
    if len(src) < 3:
        raise ValueError("Need at least 3 points for similarity alignment")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    cov = (dst_centered.T @ src_centered) / len(src)
    u, singular_values, vt = np.linalg.svd(cov)
    d = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1, -1] = -1.0
    r = u @ d @ vt
    var_src = np.mean(np.sum(src_centered * src_centered, axis=1))
    scale = float(np.sum(singular_values * np.diag(d)) / max(var_src, 1e-12))
    t = dst_mean - scale * (r @ src_mean)
    return scale, r, t


def align_gt_poses_to_pred(gt_poses: np.ndarray, pred_poses: np.ndarray) -> np.ndarray:
    count = min(len(gt_poses), len(pred_poses))
    if count < 3:
        return gt_poses[:count]
    src = gt_poses[:count, :3, 3]
    dst = pred_poses[:count, :3, 3]
    scale, rotation, translation = umeyama_similarity(src, dst)
    aligned = gt_poses[:count].copy()
    aligned[:, :3, 3] = (scale * (rotation @ src.T) + translation[:, None]).T
    return aligned


def center_pose_sequence(poses_by_camera: Dict[str, np.ndarray], cameras: List[str], frame_count: int) -> np.ndarray:
    left = poses_by_camera[cameras[0]][:frame_count]
    right = poses_by_camera[cameras[1]][:frame_count] if len(cameras) > 1 and cameras[1] in poses_by_camera else left
    centers = np.empty_like(left)
    for idx in range(frame_count):
        centers[idx] = np.eye(4, dtype=np.float64)
        centers[idx, :3, :3] = average_rotation(left[idx, :3, :3], right[idx, :3, :3])
        centers[idx, :3, 3] = 0.5 * (left[idx, :3, 3] + right[idx, :3, 3])
    return centers


def center_intrinsic_sequence(
    intrinsics_by_camera: Dict[str, np.ndarray],
    cameras: List[str],
    frame_count: int,
) -> np.ndarray | None:
    if cameras[0] not in intrinsics_by_camera:
        return None
    left = intrinsics_by_camera[cameras[0]][:frame_count]
    right = intrinsics_by_camera.get(cameras[1], left)[:frame_count] if len(cameras) > 1 else left
    count = min(len(left), len(right), frame_count)
    return 0.5 * (left[:count] + right[:count])


def apply_local_camera_offset(cam2world: np.ndarray, offset: Tuple[float, float, float]) -> np.ndarray:
    pose = cam2world.copy()
    pose[:3, 3] = pose[:3, 3] + pose[:3, :3] @ np.asarray(offset, dtype=np.float64)
    return pose


def scale_camera_fov(K: np.ndarray, fov_scale: float) -> np.ndarray:
    if fov_scale <= 0:
        raise ValueError(f"--pc-fov-scale must be positive, got {fov_scale}")
    out = K.copy()
    out[0, 0] *= fov_scale
    out[1, 1] *= fov_scale
    return out


def scale_intrinsic_to_canvas(K: np.ndarray, canvas_size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = canvas_size
    source_w = max(1.0, float(K[0, 2] * 2.0))
    source_h = max(1.0, float(K[1, 2] * 2.0))
    out = K.copy()
    out[0, :] *= target_w / source_w
    out[1, :] *= target_h / source_h
    return out


def synthetic_intrinsic(size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    focal = 0.9 * max(width, height)
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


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


def draw_trajectory_panel(
    poses_by_camera: Dict[str, np.ndarray],
    frame_idx: int,
    size: Tuple[int, int],
    gt_poses: np.ndarray | None = None,
) -> np.ndarray:
    width, height = size
    panel = np.full((height, width, 3), 250, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (210, 214, 220), 1)

    trajectories: List[Tuple[str, np.ndarray, Tuple[int, int, int]]] = []
    colors = [(40, 100, 230), (40, 170, 80), (200, 80, 60), (150, 80, 180)]
    for cam_idx, (camera, poses) in enumerate(poses_by_camera.items()):
        trajectories.append((camera, poses, colors[cam_idx % len(colors)]))
    if gt_poses is not None:
        trajectories.append(("gt", gt_poses, (25, 25, 25)))

    points = []
    for _, poses, _ in trajectories:
        centers = poses[:, :3, 3]
        points.append(np.stack([centers[:, 0], centers[:, 2]], axis=1))
    all_points = np.concatenate(points, axis=0)
    all_xy, mins, scale = normalize_xy(all_points, (width, height), margin=34)

    offset = 0
    for traj_idx, (camera, poses, color) in enumerate(trajectories):
        centers = poses[:, :3, 3]
        pts = np.stack([centers[:, 0], centers[:, 2]], axis=1)
        count = len(pts)
        xy = all_xy[offset : offset + count]
        offset += count
        label = "ground truth" if camera == "gt" else CAMERA_LABELS.get(camera, camera)
        for i in range(1, count):
            cv2.line(panel, tuple(xy[i - 1]), tuple(xy[i]), color, 2, cv2.LINE_AA)
        idx = min(frame_idx, count - 1)
        if count > 0:
            cv2.circle(panel, tuple(xy[idx]), 6, color, -1, cv2.LINE_AA)
            cv2.circle(panel, tuple(xy[0]), 4, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.putText(panel, label, (18, 30 + traj_idx * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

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
    # Workers only read these arrays.  Marking them read-only keeps Linux fork's
    # copy-on-write pages shared instead of accidentally duplicating the cloud.
    points.setflags(write=False)
    colors.setflags(write=False)
    return points, colors


def open_video_writer(
    out_path: Path,
    fps: float,
    size: Tuple[int, int],
) -> Tuple[cv2.VideoWriter, Path, str]:
    suffix = out_path.suffix.lower()
    h264_codecs = ["avc1", "H264", "x264"]
    codec_candidates = h264_codecs if suffix == ".mp4" else ["MJPG", "XVID"]
    for codec in codec_candidates:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            print(f"[vis_kitti] using video codec {codec}")
            return writer, out_path, codec
        writer.release()

    if suffix == ".mp4":
        temp_path = out_path.with_name(f"{out_path.stem}.tmp.mp4")
        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            size,
        )
        if writer.isOpened():
            print("[vis_kitti] using temporary codec mp4v; transcoding final output to H.264")
            return writer, temp_path, "mp4v"
        writer.release()
    raise RuntimeError(f"Could not open video writer for {out_path}")


def ensure_h264_video(temp_path: Path, out_path: Path, codec: str) -> None:
    if temp_path == out_path and codec in {"avc1", "H264", "x264"}:
        return

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "OpenCV could not write H.264 directly and ffmpeg was not found for transcoding. "
            f"Temporary video remains at {temp_path}."
        )

    transcode_path = out_path.with_name(f"{out_path.stem}.h264.tmp{out_path.suffix}")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(temp_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(transcode_path),
        ],
        check=True,
    )
    transcode_path.replace(out_path)
    if temp_path != out_path and temp_path.exists():
        temp_path.unlink()
    print("[vis_kitti] transcoded final video to H.264")


def project_points(
    points_world: np.ndarray,
    cam2world: np.ndarray,
    K: np.ndarray,
    image_shape: Tuple[int, int],
    max_depth: float,
    colors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image_shape
    world2cam = np.linalg.inv(cam2world).astype(np.float32)
    points = points_world.astype(np.float32, copy=False)
    K32 = K.astype(np.float32, copy=False)
    uv_parts = []
    depth_parts = []
    color_parts = []
    for start in range(0, len(points), PROJECTION_BATCH_SIZE):
        stop = min(start + PROJECTION_BATCH_SIZE, len(points))
        points_cam = points[start:stop] @ world2cam[:3, :3].T + world2cam[:3, 3]
        z = points_cam[:, 2]
        valid = (z > 0.5) & (z < max_depth)
        if not np.any(valid):
            continue
        points_cam = points_cam[valid]
        z = z[valid]
        batch_colors = colors[start:stop][valid]
        uv = points_cam @ K32.T
        uv = uv[:, :2] / uv[:, 2:3]
        valid_uv = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
            & np.isfinite(uv).all(axis=1)
        )
        if not np.any(valid_uv):
            continue
        uv_parts.append(uv[valid_uv].astype(np.int32))
        depth_parts.append(z[valid_uv].astype(np.float32))
        color_parts.append(batch_colors[valid_uv])

    if not uv_parts:
        return (
            np.empty((0, 2), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
        )
    return (
        np.concatenate(uv_parts),
        np.concatenate(depth_parts),
        np.concatenate(color_parts),
    )


def draw_rgb_points(image: np.ndarray, uv: np.ndarray, depth: np.ndarray, colors: np.ndarray, radius: int) -> None:
    if len(uv) == 0:
        return
    order = np.argsort(depth)[::-1]
    if radius <= 1:
        uv_ordered = uv[order]
        colors_ordered = colors[order]
        image[uv_ordered[:, 1], uv_ordered[:, 0]] = colors_ordered
        return
    for idx in order:
        cv2.circle(
            image,
            (int(uv[idx, 0]), int(uv[idx, 1])),
            radius,
            tuple(int(c) for c in colors[idx]),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )


def draw_pointcloud_pov(
    points: np.ndarray,
    colors: np.ndarray,
    cam2world: np.ndarray,
    K: np.ndarray,
    size: Tuple[int, int],
    max_depth: float,
    radius: int,
) -> np.ndarray:
    width, height = size
    panel = np.full((height, width, 3), 255, dtype=np.uint8)
    uv, depth, visible_colors = project_points(points, cam2world, K, (height, width), max_depth, colors)
    draw_rgb_points(panel, uv, depth, visible_colors, radius)
    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (210, 214, 220), 1)
    cv2.putText(
        panel,
        f"point cloud POV ({len(uv):,} pts)",
        (18, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (30, 34, 40),
        2,
        cv2.LINE_AA,
    )
    return panel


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
    gt_poses: np.ndarray | None,
    pc_poses: np.ndarray,
    pc_intrinsics: np.ndarray | None,
    pointcloud: Tuple[np.ndarray, np.ndarray] | None,
    pc_camera_offset: Tuple[float, float, float],
    pc_fov_scale: float,
    max_depth: float,
    point_radius: int,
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
    traj_panel = draw_trajectory_panel(poses_by_camera, frame_idx, (panel_w, bottom_h), gt_poses=gt_poses)
    canvas[bottom_y : bottom_y + bottom_h, pad : pad + panel_w] = traj_panel

    if pointcloud is not None:
        pc_pose = apply_local_camera_offset(pc_poses[frame_idx], pc_camera_offset)
        if pc_intrinsics is not None and frame_idx < len(pc_intrinsics):
            pc_K = scale_intrinsic_to_canvas(
                intrinsic4_to_matrix(pc_intrinsics[frame_idx]),
                (panel_w, bottom_h),
            )
        else:
            pc_K = synthetic_intrinsic((panel_w, bottom_h))
        pc_K = scale_camera_fov(pc_K, pc_fov_scale)
        pc_panel = draw_pointcloud_pov(
            pointcloud[0],
            pointcloud[1],
            pc_pose,
            pc_K,
            (panel_w, bottom_h),
            max_depth,
            point_radius,
        )
    else:
        pc_panel = np.full((bottom_h, panel_w, 3), 250, dtype=np.uint8)
        cv2.rectangle(pc_panel, (0, 0), (panel_w - 1, bottom_h - 1), (210, 214, 220), 1)
        cv2.putText(pc_panel, "point cloud unavailable", (18, bottom_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (70, 74, 80), 2, cv2.LINE_AA)
    canvas[bottom_y : bottom_y + bottom_h, 2 * pad + panel_w : 2 * pad + 2 * panel_w] = pc_panel

    put_label(canvas, f"frame {frame_idx + 1:04d} / {total_frames:04d}", (pad + 8, height - 22), scale=0.62)
    return canvas


def _render_frame_worker(frame_idx: int) -> np.ndarray:
    ctx = _WORKER_CTX
    if ctx is None:
        raise RuntimeError("Worker context was not initialized")
    return make_frame(
        frame_idx,
        ctx["frame_count"],
        ctx["stems"][frame_idx] if ctx["stems"] is not None else None,
        ctx["tracks"],
        ctx["cameras"],
        ctx["poses_by_camera"],
        ctx["gt_poses"],
        ctx["pc_poses"],
        ctx["pc_intrinsics"],
        ctx["pointcloud"],
        ctx["pc_camera_offset"],
        ctx["pc_fov_scale"],
        ctx["max_depth"],
        ctx["point_radius"],
        ctx["width"],
        ctx["height"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a KITTI multiview reconstruction summary video.")
    parser.add_argument("--image_dir", type=Path, default=None, help="Optional KITTI sequence directory for rendering camera-image panels.")
    parser.add_argument(
        "--gt_poses_dir",
        type=Path,
        default=Path("data/kitti/poses"),
        help="Directory containing KITTI odometry pose files like 07.txt.",
    )
    parser.add_argument("--pred", type=Path, required=True, help="VGGT-Long run output directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 path. Defaults to <pred>/kitti_multiview.mp4.")
    parser.add_argument("--cameras", default="image_2,image_3", help="Comma-separated KITTI camera folders.")
    parser.add_argument(
        "--pc-camera",
        default=None,
        help="Camera pose/intrinsic used for point-cloud POV. Defaults to the first entry in --cameras.",
    )
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--max-frames", type=int, default=0, help="Limit rendered frames. <=0 renders all common timestamps.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=DEFAULT_MAX_POINTS,
        help="Maximum random sample used for point-cloud rendering. <=0 keeps every point.",
    )
    parser.add_argument("--max-depth", type=float, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--point-radius", type=int, default=DEFAULT_POINT_RADIUS)
    parser.add_argument(
        "--pc-camera-offset",
        type=float,
        nargs=3,
        default=DEFAULT_PC_CAMERA_OFFSET,
        metavar=("X", "Y", "Z"),
        help="Virtual point-cloud camera offset in the selected --pc-camera local coordinates.",
    )
    parser.add_argument(
        "--pc-fov-scale",
        type=float,
        default=DEFAULT_PC_FOV_SCALE,
        help="Scale fx/fy for point-cloud rendering. Smaller values make the view wider.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes for frame rendering. 0 uses all available CPUs.",
    )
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
    pc_camera = args.pc_camera or cameras[0]
    if pc_camera not in poses_by_camera:
        raise ValueError(
            f"--pc-camera '{pc_camera}' is unavailable; choose one of {list(poses_by_camera)}"
        )
    frame_count = min(len(poses) for poses in poses_by_camera.values())
    if stems is not None:
        frame_count = min(frame_count, len(stems))
    if args.max_frames > 0:
        frame_count = min(frame_count, args.max_frames)
    if frame_count <= 0:
        raise RuntimeError("No frames to render")
    center_poses = center_pose_sequence(poses_by_camera, cameras, frame_count)
    sequence = args.pred.resolve().name
    gt_poses = load_gt_poses(args.gt_poses_dir, sequence)
    if gt_poses is not None:
        frame_count = min(frame_count, len(gt_poses))
        gt_poses = gt_poses[:frame_count]
        gt_poses = align_gt_poses_to_pred(gt_poses, center_poses[:frame_count])
        print(f"[vis_kitti] Loaded GT poses from {args.gt_poses_dir / f'{sequence}.txt'}")
        center_poses = center_poses[:frame_count]
    else:
        center_poses = center_poses[:frame_count]
    intrinsics_by_camera = load_pred_intrinsics(args.pred, cameras, frame_count)
    pc_poses = poses_by_camera[pc_camera][:frame_count]
    pc_intrinsics = intrinsics_by_camera.get(pc_camera)
    if pc_intrinsics is not None:
        frame_count = min(frame_count, len(pc_intrinsics))
        pc_intrinsics = pc_intrinsics[:frame_count]
    center_poses = center_poses[:frame_count]
    pc_poses = pc_poses[:frame_count]
    print(
        f"[vis_kitti] Point-cloud POV uses camera '{pc_camera}' "
        f"with local offset {tuple(args.pc_camera_offset)}"
    )

    ply_path = args.pred / "pcd" / "combined_pcd.ply"
    pointcloud = try_load_ply(ply_path, args.max_points, args.seed)
    if pointcloud is None:
        print(f"[vis_kitti] Skipping point-cloud panel; missing or unreadable {ply_path}")
    else:
        print(f"[vis_kitti] Loaded {len(pointcloud[0])} sampled points from {ply_path}")

    out_path = args.out or (args.pred / "kitti_multiview.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer, writer_path, writer_codec = open_video_writer(
        out_path,
        args.fps,
        (args.width, args.height),
    )

    auto_workers = args.workers <= 0
    workers = os.cpu_count() if auto_workers else args.workers
    workers = max(1, workers or 1)
    if auto_workers and args.max_points <= 0:
        workers = min(workers, 4)
        print(
            f"[vis_kitti] full-cloud mode: auto-limiting to {workers} workers; "
            "pass --workers explicitly to override"
        )

    if workers <= 1:
        frame_iter = (
            make_frame(
                frame_idx,
                frame_count,
                stems[frame_idx] if stems is not None else None,
                tracks,
                cameras,
                poses_by_camera,
                gt_poses,
                pc_poses,
                pc_intrinsics,
                pointcloud,
                tuple(args.pc_camera_offset),
                args.pc_fov_scale,
                args.max_depth,
                args.point_radius,
                args.width,
                args.height,
            )
            for frame_idx in range(frame_count)
        )
        for frame_idx, frame in enumerate(frame_iter):
            writer.write(np.ascontiguousarray(frame))
            if frame_idx == 0 or (frame_idx + 1) % 50 == 0 or frame_idx + 1 == frame_count:
                print(f"[vis_kitti] rendered {frame_idx + 1}/{frame_count}")
    else:
        print(f"[vis_kitti] rendering with {workers} worker processes")
        ctx = {
            "frame_count": frame_count,
            "stems": stems,
            "tracks": tracks,
            "cameras": cameras,
            "poses_by_camera": poses_by_camera,
            "gt_poses": gt_poses,
            "pc_poses": pc_poses,
            "pc_intrinsics": pc_intrinsics,
            "pointcloud": pointcloud,
            "pc_camera_offset": tuple(args.pc_camera_offset),
            "pc_fov_scale": args.pc_fov_scale,
            "max_depth": args.max_depth,
            "point_radius": args.point_radius,
            "width": args.width,
            "height": args.height,
        }
        if "fork" not in mp.get_all_start_methods():
            raise RuntimeError(
                "Shared point-cloud rendering requires the multiprocessing 'fork' start method"
            )
        # Set the context before forking. Workers inherit the same read-only NumPy
        # buffers via copy-on-write; only their per-frame projection buffers differ.
        global _WORKER_CTX
        _WORKER_CTX = ctx
        print("[vis_kitti] point cloud is shared read-only across forked workers")
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
                for frame_idx, frame in enumerate(pool.map(_render_frame_worker, range(frame_count), chunksize=1)):
                    writer.write(np.ascontiguousarray(frame))
                    if frame_idx == 0 or (frame_idx + 1) % 50 == 0 or frame_idx + 1 == frame_count:
                        print(f"[vis_kitti] rendered {frame_idx + 1}/{frame_count}")
        finally:
            _WORKER_CTX = None
    writer.release()
    ensure_h264_video(writer_path, out_path, writer_codec)
    print(f"[vis_kitti] saved {out_path}")


if __name__ == "__main__":
    main()
