#!/usr/bin/env python3
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
from plyfile import PlyData

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_vis_pcd_traj import align_pred_cam2world_to_gt

DEFAULT_GT = Path("/home/vuongho/workplace/multiview-vggt-long/data/waymo/183829460855609442")
DEFAULT_PRED = Path(
    "/home/vuongho/workplace/multiview-vggt-long/exps/waymo-multiview/"
    "2026-07-01-21-09-58_point_cam_sim3/183829460855609442"
)
DEFAULT_CAMERAS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")

# ---------------------------- USER CONFIG ----------------------------
# Edit these defaults directly if you do not want to pass CLI flags.
DEFAULT_OUTPUT_WIDTH = 1920
DEFAULT_OUTPUT_HEIGHT = 1080
DEFAULT_FPS = 6.0
DEFAULT_WORKERS = os.cpu_count() or 1

# Point cloud panel. <=0 means use all points.
DEFAULT_POINTCLOUD_MODE = "pred"  # "pred", "gt", or "both"
DEFAULT_MAX_GT_POINTS = 0
DEFAULT_MAX_PRED_POINTS = 0
DEFAULT_POINT_RADIUS = 1
DEFAULT_MAX_DEPTH = 90.0
DEFAULT_PC_CAMERA_OFFSET = (0.0, 0.0, -8.0)
DEFAULT_PC_FOV_SCALE = 0.65

# Main 16:9 layout: images | point cloud | odometry.
LAYOUT_PAD = 16
CAMERA_GRID_GAP = 8
IMAGE_PANEL_RATIO = 0.28
POINTCLOUD_PANEL_RATIO = 0.50

# Camera image labels.
CAMERA_TITLE_HEIGHT = 24
CAMERA_TITLE_FONT_SCALE = 0.58
CAMERA_TITLE_THICKNESS = 1
CAMERA_TITLE_BG = (255, 255, 255)
CAMERA_TITLE_COLOR = (25, 32, 40)
# ---------------------------------------------------------------------

RENDER_CONTEXT = {}


def load_txt_poses(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != 16:
        raise ValueError(f"Expected 16 columns in {path}, got {data.shape}")
    poses = data.reshape(-1, 4, 4)
    if not np.isfinite(poses).all():
        raise ValueError(f"Non-finite pose value in {path}")
    return poses


def load_gt_poses(gt_dir: Path, cameras: List[str]) -> Dict[str, np.ndarray]:
    out = {}
    for cam in cameras:
        files = sorted((gt_dir / "cam2world" / cam).glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No GT cam2world files for {cam}")
        out[cam] = np.stack([np.loadtxt(path, dtype=np.float64) for path in files], axis=0)
    return out


def load_pred_poses(pred_dir: Path, cameras: List[str]) -> Dict[str, np.ndarray]:
    all_views = pred_dir / "camera_poses_all_views.txt"
    if all_views.exists():
        poses = load_txt_poses(all_views)
        if poses.shape[0] % len(cameras) != 0:
            raise ValueError(f"{all_views} pose count is not divisible by camera count")
        frame_count = poses.shape[0] // len(cameras)
        return {
            cam: poses[np.arange(frame_count) * len(cameras) + cam_idx]
            for cam_idx, cam in enumerate(cameras)
        }

    out = {}
    for cam in cameras:
        files = sorted((pred_dir / cam).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No predicted poses for {cam}")
        out[cam] = np.stack([np.load(path)["pose"] for path in files], axis=0)
    return out


def intrinsic4_to_matrix(values: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = np.asarray(values, dtype=np.float64).reshape(4)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def normalize_colors(colors: np.ndarray) -> np.ndarray:
    colors = np.asarray(colors)
    if colors.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    if colors.dtype.kind == "f" and colors.max(initial=0.0) <= 1.0:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def load_ply(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(path)
    vertex = ply["vertex"]
    points = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32)
    names = vertex.data.dtype.names
    if all(name in names for name in ("red", "green", "blue")):
        colors = np.column_stack([vertex["red"], vertex["green"], vertex["blue"]])
    else:
        colors = np.full((len(points), 3), 220, dtype=np.uint8)
    finite = np.isfinite(points).all(axis=1)
    return points[finite], normalize_colors(colors[finite])


def load_gt_points(gt_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    npz = gt_dir / "GT_points.npz"
    if npz.exists():
        data = np.load(npz)
        return data["points"].astype(np.float32), normalize_colors(data["colors"])
    return load_ply(gt_dir / "points3d.ply")


def load_pred_points(pred_dir: Path, cameras: List[str], source: str) -> Tuple[np.ndarray, np.ndarray, str]:
    if source in ("auto", "tps") and (pred_dir / "tps_fitted_points.npz").exists():
        data = np.load(pred_dir / "tps_fitted_points.npz")
        return data["world_points_tps"].astype(np.float32), normalize_colors(data["colors"]), "tps_fitted_points.npz"

    if source in ("auto", "combined_ply") and (pred_dir / "pcd" / "combined_pcd.ply").exists():
        points, colors = load_ply(pred_dir / "pcd" / "combined_pcd.ply")
        return points, colors, "pcd/combined_pcd.ply"

    points, colors = [], []
    for cam in cameras:
        for path in sorted((pred_dir / cam).glob("*.npz")):
            data = np.load(path)
            if "point" not in data or "color" not in data:
                continue
            mask = data["mask"] if "mask" in data else np.ones(data["point"].shape[:2], dtype=bool)
            points.append(data["point"][mask])
            colors.append(data["color"][mask])
    if not points:
        raise FileNotFoundError("Could not find predicted points in TPS, combined PLY, or camera npz files")
    return np.concatenate(points).astype(np.float32), normalize_colors(np.concatenate(colors)), "camera npz"


def sample(points: np.ndarray, colors: np.ndarray, max_points: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(points) <= max_points:
        return points, colors
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=max_points, replace=False)
    return points[idx], colors[idx]


def align_prediction(
    gt_poses: Dict[str, np.ndarray],
    pred_poses: Dict[str, np.ndarray],
    pred_points: np.ndarray,
    ref_camera: str,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], dict]:
    frame_count = min(len(gt_poses[ref_camera]), len(pred_poses[ref_camera]))
    R, t, s, pred_ref_aligned, metrics = align_pred_cam2world_to_gt(
        gt_poses[ref_camera][:frame_count],
        pred_poses[ref_camera][:frame_count],
        visualize=False,
        save_plot_path=None,
    )
    aligned_points = (s * (R @ pred_points.T) + t[:, None]).T.astype(np.float32)
    aligned_poses = {}
    for cam, poses in pred_poses.items():
        aligned = np.empty_like(poses[:frame_count])
        for i, pose in enumerate(poses[:frame_count]):
            aligned[i] = np.eye(4, dtype=np.float64)
            aligned[i, :3, :3] = R @ pose[:3, :3]
            aligned[i, :3, 3] = s * (R @ pose[:3, 3]) + t
        aligned_poses[cam] = aligned
    aligned_poses[ref_camera] = pred_ref_aligned[:frame_count]
    return aligned_points, aligned_poses, {"scale": s, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a Waymo reconstruction/pose comparison video from the FRONT camera POV."
    )
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT, help="Ground-truth Waymo scene directory.")
    parser.add_argument("--pred", type=Path, default=DEFAULT_PRED, help="Prediction scene directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output mp4 path.")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--width", type=int, default=DEFAULT_OUTPUT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_OUTPUT_HEIGHT)
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of render workers. Defaults to the available CPU count.",
    )
    parser.add_argument("--pov-camera", default="FRONT", help="Camera used as the video POV.")
    parser.add_argument(
        "--cameras",
        default=",".join(DEFAULT_CAMERAS),
        help="Comma-separated camera order matching camera_poses_all_views.txt.",
    )
    parser.add_argument("--max-gt-points", type=int, default=DEFAULT_MAX_GT_POINTS, help="Max GT points. <=0 means use all points.")
    parser.add_argument("--max-pred-points", type=int, default=DEFAULT_MAX_PRED_POINTS, help="Max pred points. <=0 means use all points.")
    parser.add_argument("--max-depth", type=float, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--point-radius", type=int, default=DEFAULT_POINT_RADIUS)
    parser.add_argument(
        "--pc-camera-offset",
        type=float,
        nargs=3,
        default=DEFAULT_PC_CAMERA_OFFSET,
        metavar=("X", "Y", "Z"),
        help="Virtual point-cloud camera offset in the POV camera local frame. "
        "Default moves the render camera behind FRONT.",
    )
    parser.add_argument(
        "--pc-fov-scale",
        type=float,
        default=DEFAULT_PC_FOV_SCALE,
        help="Scale fx/fy for point-cloud rendering. Smaller values make the view wider.",
    )
    parser.add_argument(
        "--pointcloud",
        choices=("pred", "gt", "both"),
        default=DEFAULT_POINTCLOUD_MODE,
        help="Point cloud shown in the point-cloud panel. Default shows the reconstructed prediction only.",
    )
    parser.add_argument(
        "--layout",
        choices=("separate", "overlay"),
        default="separate",
        help="'separate' renders point cloud, camera views, and odometry as separate panels; "
        "'overlay' overlays point cloud on the FRONT image.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--pred-point-source",
        choices=("auto", "tps", "combined_ply", "camera_npz"),
        default="auto",
    )
    return parser.parse_args()


def load_intrinsic(gt_dir: Path, camera: str) -> np.ndarray:
    mat = np.loadtxt(gt_dir / "intrinsic" / f"{camera}.txt", dtype=np.float64)
    return intrinsic4_to_matrix(mat) if mat.shape == (4,) else mat[:3, :3]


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


def scale_intrinsic_to_canvas(K: np.ndarray, source_size: Tuple[int, int], canvas_size: Tuple[int, int]) -> np.ndarray:
    source_w, source_h = source_size
    target_w, target_h = canvas_size
    out = K.copy()
    out[0, :] *= target_w / source_w
    out[1, :] *= target_h / source_h
    return out


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_cover(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = max(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return resized[y0 : y0 + target_h, x0 : x0 + target_w]


def resize_fit(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 245, dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def resize_fit_top(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 245, dtype=np.uint8)
    x0 = (target_w - nw) // 2
    canvas[0:nh, x0 : x0 + nw] = resized
    return canvas


def resize_fit_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def fit_top_content_height(image: np.ndarray, size: Tuple[int, int]) -> int:
    target_w, target_h = size
    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    return min(target_h, int(round(h * scale)))


def camera_display_name(camera: str) -> str:
    return camera.replace("_", " ")


def camera_display_order(cameras: List[str]) -> List[str]:
    priority = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]
    ordered = [cam for cam in priority if cam in cameras]
    ordered.extend(cam for cam in cameras if cam not in ordered)
    return ordered


def draw_centered_text(
    image: np.ndarray,
    text: str,
    y_center: int,
    color: Tuple[int, int, int],
    font_scale: float,
    thickness: int,
) -> None:
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x = max(0, (image.shape[1] - text_w) // 2)
    y = max(text_h, int(round(y_center + (text_h - baseline) / 2)))
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def make_labeled_camera_tile(image: np.ndarray, label: str, size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    title_h = min(CAMERA_TITLE_HEIGHT, max(0, height - 1))
    tile = np.full((height, width, 3), CAMERA_TITLE_BG, dtype=np.uint8)
    if title_h > 0:
        draw_centered_text(
            tile[:title_h],
            camera_display_name(label),
            title_h // 2,
            CAMERA_TITLE_COLOR,
            CAMERA_TITLE_FONT_SCALE,
            CAMERA_TITLE_THICKNESS,
        )
    image_area_h = height - title_h
    if image_area_h > 0:
        tile[title_h:height] = resize_fit_top(image, (width, image_area_h))
    return tile


def camera_tile_content_height(image: np.ndarray, size: Tuple[int, int]) -> int:
    width, height = size
    title_h = min(CAMERA_TITLE_HEIGHT, max(0, height - 1))
    image_area_h = height - title_h
    if image_area_h <= 0:
        return title_h
    return title_h + fit_top_content_height(image, (width, image_area_h))


def draw_camera_title(canvas: np.ndarray, label: str, x_center: int, y_top: int) -> None:
    text = camera_display_name(label)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = CAMERA_TITLE_FONT_SCALE
    thickness = CAMERA_TITLE_THICKNESS
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x = max(0, int(round(x_center - text_w / 2)))
    y = max(text_h, int(round(y_top + (CAMERA_TITLE_HEIGHT + text_h - baseline) / 2)))
    cv2.putText(
        canvas,
        text,
        (x, y),
        font,
        font_scale,
        CAMERA_TITLE_COLOR,
        thickness,
        cv2.LINE_AA,
    )


def paste_camera_view(
    canvas: np.ndarray,
    image: np.ndarray,
    label: str,
    xy: Tuple[int, int],
    size: Tuple[int, int],
) -> int:
    x, y = xy
    target_w, target_h = size
    image_area_h = target_h - CAMERA_TITLE_HEIGHT
    if image_area_h <= 0:
        return 0
    resized = resize_fit_image(image, (target_w, image_area_h))
    image_h, image_w = resized.shape[:2]
    x0 = x + (target_w - image_w) // 2
    y0 = y + CAMERA_TITLE_HEIGHT
    if y0 >= canvas.shape[0]:
        return CAMERA_TITLE_HEIGHT
    image_h = min(image_h, canvas.shape[0] - y0)
    draw_camera_title(canvas, label, x0 + image_w // 2, y)
    canvas[y0 : y0 + image_h, x0 : x0 + image_w] = resized
    return CAMERA_TITLE_HEIGHT + image_h


def draw_timestep_bottom_left(canvas: np.ndarray, frame_idx: int, frame_count: int) -> None:
    text = f"timestep {frame_idx + 1:03d}/{frame_count:03d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.72
    thickness = 2
    margin = LAYOUT_PAD
    pad_x = 10
    pad_y = 7
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    box_w = text_w + pad_x * 2
    box_h = text_h + baseline + pad_y * 2
    x0 = margin
    y0 = canvas.shape[0] - margin - box_h
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (25, 32, 40), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
    cv2.putText(
        canvas,
        text,
        (x0 + pad_x, y0 + pad_y + text_h),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def project_points(
    points_world: np.ndarray,
    cam2world: np.ndarray,
    K: np.ndarray,
    image_shape: Tuple[int, int],
    max_depth: float,
    colors: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    height, width = image_shape
    world2cam = np.linalg.inv(cam2world).astype(np.float32)
    points = points_world.astype(np.float32, copy=False)
    points_cam = points @ world2cam[:3, :3].T + world2cam[:3, 3]
    z = points_cam[:, 2]
    valid = (z > 0.5) & (z < max_depth)
    points_cam = points_cam[valid]
    z = z[valid]
    if colors is not None:
        colors = colors[valid]
    K32 = K.astype(np.float32, copy=False)
    uv = points_cam @ K32.T
    uv = uv[:, :2] / uv[:, 2:3]
    valid_uv = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
        & np.isfinite(uv).all(axis=1)
    )
    colors_out = colors[valid_uv] if colors is not None else None
    return uv[valid_uv].astype(np.int32), z[valid_uv].astype(np.float32), colors_out


def depth_colors(depth: np.ndarray, near_color: np.ndarray, far_color: np.ndarray, max_depth: float) -> np.ndarray:
    t = np.clip(depth / max_depth, 0.0, 1.0)[:, None]
    colors = (1.0 - t) * near_color[None, :] + t * far_color[None, :]
    return np.clip(colors, 0, 255).astype(np.uint8)


def draw_points(
    image: np.ndarray,
    uv: np.ndarray,
    depth: np.ndarray,
    near_color: Tuple[int, int, int],
    far_color: Tuple[int, int, int],
    max_depth: float,
    radius: int,
) -> None:
    if len(uv) == 0:
        return
    colors = depth_colors(depth, np.array(near_color), np.array(far_color), max_depth)
    order = np.argsort(depth)[::-1]
    for idx in order:
        cv2.circle(
            image,
            (int(uv[idx, 0]), int(uv[idx, 1])),
            radius,
            tuple(int(c) for c in colors[idx]),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )


def draw_rgb_points(
    image: np.ndarray,
    uv: np.ndarray,
    depth: np.ndarray,
    colors: np.ndarray,
    radius: int,
) -> None:
    if len(uv) == 0:
        return
    if radius <= 1:
        order = np.argsort(depth)[::-1]
        uv_ordered = uv[order]
        colors_ordered = colors[order]
        valid = (
            (uv_ordered[:, 0] >= 0)
            & (uv_ordered[:, 0] < image.shape[1])
            & (uv_ordered[:, 1] >= 0)
            & (uv_ordered[:, 1] < image.shape[0])
        )
        uv_ordered = uv_ordered[valid]
        colors_ordered = colors_ordered[valid]
        image[uv_ordered[:, 1], uv_ordered[:, 0]] = colors_ordered
        return
    order = np.argsort(depth)[::-1]
    for idx in order:
        cv2.circle(
            image,
            (int(uv[idx, 0]), int(uv[idx, 1])),
            radius,
            tuple(int(c) for c in colors[idx]),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )


def make_pointcloud_panel(
    gt_points: np.ndarray,
    gt_colors: np.ndarray,
    pred_points: np.ndarray,
    pred_colors: np.ndarray,
    cam2world: np.ndarray,
    K: np.ndarray,
    panel_size: Tuple[int, int],
    max_depth: float,
    radius: int,
    pointcloud_mode: str,
) -> np.ndarray:
    panel_w, panel_h = panel_size
    panel = np.full((panel_h, panel_w, 3), 255, dtype=np.uint8)

    gt_uv = gt_depth = gt_rgb = None
    pred_uv = pred_depth = pred_rgb = None
    if pointcloud_mode in ("gt", "both"):
        gt_uv, gt_depth, gt_rgb = project_points(gt_points, cam2world, K, (panel_h, panel_w), max_depth, gt_colors)
    if pointcloud_mode in ("pred", "both"):
        pred_uv, pred_depth, pred_rgb = project_points(pred_points, cam2world, K, (panel_h, panel_w), max_depth, pred_colors)

    cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), (210, 214, 220), 1)
    if pointcloud_mode in ("gt", "both"):
        draw_rgb_points(panel, gt_uv, gt_depth, gt_rgb, radius)
    if pointcloud_mode in ("pred", "both"):
        draw_rgb_points(panel, pred_uv, pred_depth, pred_rgb, radius)

    return panel


def add_label(image: np.ndarray, text: str, xy: Tuple[int, int], color: Tuple[int, int, int]) -> None:
    x, y = xy
    cv2.putText(image, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def draw_trajectory_panel(
    gt_traj: np.ndarray,
    pred_traj: np.ndarray,
    frame_idx: int,
    size: Tuple[int, int],
) -> np.ndarray:
    width, height = size
    panel = np.full((height, width, 3), 255, dtype=np.uint8)
    margin = 44
    forward = gt_traj[-1, :2] - gt_traj[0, :2]
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-6:
        forward = np.array([0.0, 1.0], dtype=np.float64)
    else:
        forward = forward / forward_norm
    lateral = np.array([forward[1], -forward[0]], dtype=np.float64)

    def to_forward_coords(points: np.ndarray) -> np.ndarray:
        xy_world = points[:, :2] - gt_traj[0, :2]
        return np.column_stack([xy_world @ lateral, xy_world @ forward])

    gt_xy = to_forward_coords(gt_traj)
    pred_xy = to_forward_coords(pred_traj)
    xy = np.concatenate([gt_xy, pred_xy], axis=0)
    lo = np.nanpercentile(xy, 1, axis=0)
    hi = np.nanpercentile(xy, 99, axis=0)
    center = (lo + hi) * 0.5
    extent = max(float(np.max(hi - lo)), 1e-6)
    scale = min((width - 2 * margin) / extent, (height - 2 * margin) / extent)

    def to_px(points: np.ndarray) -> np.ndarray:
        out = np.empty((len(points), 2), dtype=np.int32)
        out[:, 0] = np.round((points[:, 0] - center[0]) * scale + width / 2).astype(np.int32)
        out[:, 1] = np.round(height / 2 - (points[:, 1] - center[1]) * scale).astype(np.int32)
        return out

    gt_px = to_px(gt_xy)
    pred_px_full = to_px(pred_xy)
    pred_px_visible = pred_px_full[: frame_idx + 1]
    cv2.polylines(panel, [gt_px], False, (48, 100, 220), 3, cv2.LINE_AA)
    if len(pred_px_visible) >= 2:
        cv2.polylines(panel, [pred_px_visible], False, (220, 68, 45), 3, cv2.LINE_AA)
    cv2.circle(panel, tuple(gt_px[frame_idx]), 7, (48, 100, 220), -1, cv2.LINE_AA)
    cv2.circle(panel, tuple(pred_px_full[frame_idx]), 7, (220, 68, 45), -1, cv2.LINE_AA)
    return panel


def make_camera_strip(gt_dir: Path, cameras: List[str], frame_idx: int, size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    gap = CAMERA_GRID_GAP
    display_cameras = camera_display_order(cameras)
    cell_w = (width - gap * (len(display_cameras) - 1)) // len(display_cameras)
    strip = np.full((height, width, 3), 238, dtype=np.uint8)
    x = 0
    for cam in display_cameras:
        path = gt_dir / "image" / cam / f"{frame_idx:03d}.jpg"
        tile = make_labeled_camera_tile(read_rgb(path), cam, (cell_w, height))
        strip[:, x : x + cell_w] = tile
        x += cell_w + gap
    return strip


def make_camera_grid(gt_dir: Path, cameras: List[str], frame_idx: int, size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    gap = CAMERA_GRID_GAP
    cols = 2
    rows = 3
    cell_w = (width - gap * (cols - 1)) // cols
    cell_h = (height - gap * (rows - 1)) // rows
    grid = np.full((height, width, 3), 238, dtype=np.uint8)
    placements = [
        ("FRONT", 0, 0, 2),
        ("FRONT_LEFT", 1, 0, 1),
        ("FRONT_RIGHT", 1, 1, 1),
        ("SIDE_LEFT", 2, 0, 1),
        ("SIDE_RIGHT", 2, 1, 1),
    ]
    remaining = [cam for cam in cameras if cam not in {item[0] for item in placements}]
    placements.extend((cam, i // cols, i % cols, 1) for i, cam in enumerate(remaining, start=6))

    middle_content_h = 0
    for cam in ("FRONT_LEFT", "FRONT_RIGHT"):
        if cam not in cameras:
            continue
        path = gt_dir / "image" / cam / f"{frame_idx:03d}.jpg"
        middle_content_h = max(
            middle_content_h,
            CAMERA_TITLE_HEIGHT + fit_top_content_height(
                read_rgb(path),
                (cell_w, max(1, cell_h - CAMERA_TITLE_HEIGHT)),
            ),
        )
    row_y = {
        0: 0,
        1: cell_h + gap,
        2: (cell_h + gap) + (middle_content_h or cell_h) + gap,
    }

    for cam, row, col, col_span in placements:
        if cam not in cameras or row >= rows:
            continue
        x = col * (cell_w + gap)
        y = row_y.get(row, row * (cell_h + gap))
        tile_w = cell_w * col_span + gap * (col_span - 1)
        path = gt_dir / "image" / cam / f"{frame_idx:03d}.jpg"
        if y < height:
            paste_camera_view(
                grid,
                read_rgb(path),
                cam,
                (x, y),
                (tile_w, min(cell_h, height - y)),
            )
    return grid


def compose_separate_frame(
    pointcloud_panel: np.ndarray,
    views_panel: np.ndarray,
    traj_panel: np.ndarray,
    frame_idx: int,
    frame_count: int,
    output_size: Tuple[int, int],
) -> np.ndarray:
    width, height = output_size
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    pad = LAYOUT_PAD
    title_h = 0
    usable_h = height - title_h - pad * 2
    left_w = int(width * IMAGE_PANEL_RATIO)
    mid_w = int(width * POINTCLOUD_PANEL_RATIO)
    right_w = width - left_w - mid_w - pad * 4

    views = resize_fit(views_panel, (left_w, usable_h))
    pc = resize_fit(pointcloud_panel, (mid_w, usable_h))
    traj = resize_fit(traj_panel, (right_w, usable_h))

    x0 = pad
    y0 = title_h + pad
    canvas[y0 : y0 + usable_h, x0 : x0 + left_w] = views
    x1 = x0 + left_w + pad
    canvas[y0 : y0 + usable_h, x1 : x1 + mid_w] = pc
    x2 = x1 + mid_w + pad
    canvas[y0 : y0 + usable_h, x2 : x2 + right_w] = traj
    draw_timestep_bottom_left(canvas, frame_idx, frame_count)

    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def compose_frame(
    front_overlay: np.ndarray,
    strip: np.ndarray,
    traj_panel: np.ndarray,
    frame_idx: int,
    frame_count: int,
    output_size: Tuple[int, int],
) -> np.ndarray:
    width, height = output_size
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    pad = LAYOUT_PAD
    title_h = 52
    strip_h = strip.shape[0]
    side_w = traj_panel.shape[1]
    main_w = width - side_w - pad * 3
    main_h = height - title_h - strip_h - pad * 3

    main = resize_fit(front_overlay, (main_w, main_h))
    canvas[title_h + pad : title_h + pad + main_h, pad : pad + main_w] = main
    canvas[title_h + pad : title_h + pad + traj_panel.shape[0], pad * 2 + main_w : pad * 2 + main_w + side_w] = traj_panel
    canvas[height - pad - strip_h : height - pad, pad : pad + strip.shape[1]] = strip

    cv2.putText(
        canvas,
        f"FRONT POV point cloud projection | timestep {frame_idx + 1:02d}/{frame_count:02d}",
        (pad, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (25, 32, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, "GT cloud", (pad + 700, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (40, 185, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Pred cloud", (pad + 810, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 76, 50), 2, cv2.LINE_AA)
    draw_timestep_bottom_left(canvas, frame_idx, frame_count)
    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def render_frame_worker(frame_idx: int) -> np.ndarray:
    ctx = RENDER_CONTEXT
    gt_dir = ctx["gt_dir"]
    cameras = ctx["cameras"]
    args = ctx["args"]
    gt_poses = ctx["gt_poses"]
    pred_poses = ctx["pred_poses"]
    gt_points = ctx["gt_points"]
    gt_colors = ctx["gt_colors"]
    pred_points = ctx["pred_points"]
    pred_colors = ctx["pred_colors"]
    K = ctx["K"]
    frame_count = ctx["frame_count"]
    side_w = ctx["side_w"]
    traj_h = ctx["traj_h"]
    strip_size = ctx["strip_size"]
    separate_pc_size = ctx["separate_pc_size"]
    separate_views_size = ctx["separate_views_size"]

    front_path = gt_dir / "image" / args.pov_camera / f"{frame_idx:03d}.jpg"
    front_image = read_rgb(front_path)
    image_h, image_w = front_image.shape[:2]
    traj_panel = draw_trajectory_panel(
        gt_poses[args.pov_camera][:, :3, 3],
        pred_poses[args.pov_camera][:, :3, 3],
        frame_idx,
        (side_w, traj_h),
    )
    if args.layout == "separate":
        pc_pose = apply_local_camera_offset(
            gt_poses[args.pov_camera][frame_idx],
            tuple(args.pc_camera_offset),
        )
        pc_panel_K = scale_camera_fov(
            scale_intrinsic_to_canvas(K, (image_w, image_h), separate_pc_size),
            args.pc_fov_scale,
        )
        pointcloud_panel = make_pointcloud_panel(
            gt_points,
            gt_colors,
            pred_points,
            pred_colors,
            pc_pose,
            pc_panel_K,
            separate_pc_size,
            args.max_depth,
            args.point_radius,
            args.pointcloud,
        )
        views_panel = make_camera_grid(gt_dir, cameras, frame_idx, separate_views_size)
        return compose_separate_frame(
            pointcloud_panel,
            views_panel,
            traj_panel,
            frame_idx,
            frame_count,
            (args.width, args.height),
        )

    overlay = front_image
    pc_pose = apply_local_camera_offset(
        gt_poses[args.pov_camera][frame_idx],
        tuple(args.pc_camera_offset),
    )
    overlay_K = scale_camera_fov(
        scale_intrinsic_to_canvas(K, (image_w, image_h), (image_w, image_h)),
        args.pc_fov_scale,
    )
    gt_uv, gt_depth, _ = project_points(
        gt_points,
        pc_pose,
        overlay_K,
        (image_h, image_w),
        args.max_depth,
    )
    pred_uv, pred_depth, _ = project_points(
        pred_points,
        pc_pose,
        overlay_K,
        (image_h, image_w),
        args.max_depth,
    )
    draw_points(overlay, gt_uv, gt_depth, (20, 230, 255), (30, 80, 180), args.max_depth, args.point_radius)
    draw_points(overlay, pred_uv, pred_depth, (255, 80, 40), (150, 20, 25), args.max_depth, args.point_radius)
    add_label(overlay, f"GT points: {len(gt_uv):,}", (28, 52), (20, 230, 255))
    add_label(overlay, f"Pred points: {len(pred_uv):,}", (28, 88), (255, 100, 70))
    strip = make_camera_strip(gt_dir, cameras, frame_idx, strip_size)
    return compose_frame(
        overlay,
        strip,
        traj_panel,
        frame_idx,
        frame_count,
        (args.width, args.height),
    )


def init_worker() -> None:
    cv2.setNumThreads(1)


def open_video_writer(out_path: Path, fps: float, size: Tuple[int, int]) -> Tuple[cv2.VideoWriter, Path, str]:
    suffix = out_path.suffix.lower()
    h264_codecs = ["avc1", "H264", "x264"]
    codec_candidates = h264_codecs if suffix == ".mp4" else ["MJPG", "XVID"]
    for codec in codec_candidates:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            print(f"[vis_waymo] using video codec {codec}")
            return writer, out_path, codec
        writer.release()

    if suffix == ".mp4":
        temp_path = out_path.with_name(f"{out_path.stem}.tmp.mp4")
        writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if writer.isOpened():
            print("[vis_waymo] using temporary codec mp4v; transcoding final output to H.264")
            return writer, temp_path, "mp4v"
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {out_path}")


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
    cmd = [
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
    ]
    subprocess.run(cmd, check=True)
    transcode_path.replace(out_path)
    if temp_path != out_path and temp_path.exists():
        temp_path.unlink()
    print("[vis_waymo] transcoded final video to H.264")


def main() -> None:
    args = parse_args()
    gt_dir = args.gt.expanduser().resolve()
    pred_dir = args.pred.expanduser().resolve()
    if args.workers <= 0:
        args.workers = DEFAULT_WORKERS
    cameras = [cam.strip() for cam in args.cameras.split(",") if cam.strip()]
    if args.pov_camera not in cameras:
        raise ValueError(f"--pov-camera must be in --cameras; got {args.pov_camera}")

    out_path = args.out
    if out_path is None:
        out_path = pred_dir / f"{pred_dir.name}.mp4"
    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gt_poses = load_gt_poses(gt_dir, cameras)
    pred_poses = load_pred_poses(pred_dir, cameras)
    frame_count = min(min(len(p) for p in gt_poses.values()), min(len(p) for p in pred_poses.values()))
    gt_poses = {cam: poses[:frame_count] for cam, poses in gt_poses.items()}
    pred_poses = {cam: poses[:frame_count] for cam, poses in pred_poses.items()}

    needs_gt_cloud = args.pointcloud in ("gt", "both") or args.layout == "overlay"
    if needs_gt_cloud:
        gt_points, gt_colors = load_gt_points(gt_dir)
    else:
        gt_points = np.empty((0, 3), dtype=np.float32)
        gt_colors = np.empty((0, 3), dtype=np.uint8)
    pred_points, pred_colors, pred_source = load_pred_points(pred_dir, cameras, args.pred_point_source)
    pred_points, pred_poses, alignment_info = align_prediction(gt_poses, pred_poses, pred_points, args.pov_camera)
    if needs_gt_cloud:
        gt_points, gt_colors = sample(gt_points, gt_colors, args.max_gt_points, args.seed)
    pred_points, pred_colors = sample(pred_points, pred_colors, args.max_pred_points, args.seed + 1)

    K = load_intrinsic(gt_dir, args.pov_camera)
    writer, writer_path, writer_codec = open_video_writer(out_path, args.fps, (args.width, args.height))

    print(f"Frames: {frame_count}")
    print(f"GT points shown: {len(gt_points):,}")
    print(f"Pred points shown: {len(pred_points):,} from {pred_source}")
    print(f"Alignment: {alignment_info['metrics']}")
    print(f"Workers: {args.workers}")
    print(f"Point-cloud camera offset: {tuple(args.pc_camera_offset)}")
    print(f"Point-cloud FOV scale: {args.pc_fov_scale}")

    side_w = max(360, args.width // 4)
    traj_h = args.height - 52 - LAYOUT_PAD * 2
    strip_size = (args.width - LAYOUT_PAD * 2, max(150, args.height // 5))
    separate_pc_size = (
        max(640, int(args.width * POINTCLOUD_PANEL_RATIO)),
        args.height - LAYOUT_PAD * 2,
    )
    separate_views_size = (
        max(320, int(args.width * IMAGE_PANEL_RATIO)),
        args.height - LAYOUT_PAD * 2,
    )

    RENDER_CONTEXT.update(
        {
            "gt_dir": gt_dir,
            "cameras": cameras,
            "args": args,
            "gt_poses": gt_poses,
            "pred_poses": pred_poses,
            "gt_points": gt_points,
            "gt_colors": gt_colors,
            "pred_points": pred_points,
            "pred_colors": pred_colors,
            "K": K,
            "frame_count": frame_count,
            "side_w": side_w,
            "traj_h": traj_h,
            "strip_size": strip_size,
            "separate_pc_size": separate_pc_size,
            "separate_views_size": separate_views_size,
        }
    )

    if args.workers <= 1:
        frame_iter = map(render_frame_worker, range(frame_count))
        for frame_idx, frame in enumerate(frame_iter):
            writer.write(frame)
            print(f"Rendered {frame_idx + 1}/{frame_count}", end="\r", flush=True)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=init_worker) as pool:
            for frame_idx, frame in enumerate(pool.imap(render_frame_worker, range(frame_count))):
                writer.write(frame)
                print(f"Rendered {frame_idx + 1}/{frame_count}", end="\r", flush=True)

    writer.release()
    ensure_h264_video(writer_path, out_path, writer_codec)
    print(f"\nWrote video: {out_path}")


if __name__ == "__main__":
    main()
