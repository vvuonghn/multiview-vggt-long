#!/usr/bin/env python3
"""Extract nuScenes keyframes to TALO format and build colorized LiDAR GT.

The script is standalone relative to this repository. Full extraction requires
``nuscenes-devkit``. ``--gt-only`` only requires NumPy and Pillow and can be
used on an existing TALO-format scene directory.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_DATA_ROOT = Path("/home/vuongho/workplace/dataset/nuscenes/Trainval")
DEFAULT_TARGET_DIR = Path(
    "/home/vuongho/workplace/multiview-vggt-long/data/nuscenes"
)
DEFAULT_SCENES = (
    "scene-0003",
    "scene-0012",
    "scene-0013",
    "scene-0036",
    "scene-0039",
    "scene-0092",
    "scene-0094",
)
CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
    "CAM_FRONT_RIGHT",
)

# Approximate nuScenes ego-vehicle bounds, matching TALO's extractor.
EGO_WIDTH = 1.73
EGO_LENGTH = 4.08
EGO_HEIGHT = 1.84
EGO_EPS = 0.1


def _sample_rgb_bilinear(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample RGB values at floating-point pixel coordinates."""

    try:
        import cv2

        return cv2.remap(
            image,
            uv[:, 0].astype(np.float32),
            uv[:, 1].astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
        ).reshape(-1, 3)
    except ImportError:
        pass

    height, width = image.shape[:2]
    x = uv[:, 0]
    y = uv[:, 1]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]

    top = image[y0, x0].astype(np.float32) * (1.0 - wx)
    top += image[y0, x1].astype(np.float32) * wx
    bottom = image[y1, x0].astype(np.float32) * (1.0 - wx)
    bottom += image[y1, x1].astype(np.float32) * wx
    return top * (1.0 - wy) + bottom * wy


def _write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write XYZ float32 and RGB uint8 as a binary little-endian PLY."""

    colors_u8 = np.clip(np.rint(colors * 255.0), 0, 255).astype(np.uint8)
    vertex = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"], vertex["y"], vertex["z"] = points.T
    vertex["red"], vertex["green"], vertex["blue"] = colors_u8.T

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertex)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        vertex.tofile(handle)


def export_points3d_ply(npz_path: Path, ply_path: Path) -> int:
    """Export a TALO GT cache to PLY and return its point count."""

    with np.load(npz_path) as data:
        points = np.asarray(data["points"], dtype=np.float32)
        colors = np.asarray(data["colors"], dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points shaped (N, 3), got {points.shape}")
    if colors.shape != points.shape:
        raise ValueError(f"Point/color mismatch: {points.shape} vs {colors.shape}")

    valid = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    points = points[valid]
    colors = np.clip(colors[valid], 0.0, 1.0)
    _write_binary_ply(ply_path, points, colors)
    return len(points)


def build_scene_gt(scene_dir: Path, force: bool = False) -> int:
    """Colorize world-frame LiDAR using all six cameras and cache the result."""

    gt_path = scene_dir / "GT_points.npz"
    ply_path = scene_dir / "points3d.ply"
    if gt_path.exists() and not force:
        count = export_points3d_ply(gt_path, ply_path)
        print(f"{scene_dir.name}: reused GT_points.npz; exported {count:,} PLY points")
        return count

    lidar_paths = sorted((scene_dir / "lidar").glob("*.bin"))
    if not lidar_paths:
        raise FileNotFoundError(f"No LiDAR files found under {scene_dir / 'lidar'}")

    intrinsics = {}
    for camera in CAMERAS:
        path = scene_dir / "intrinsic" / f"{camera}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing intrinsic: {path}")
        matrix = np.loadtxt(path, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError(f"Expected 3x3 intrinsic at {path}, got {matrix.shape}")
        intrinsics[camera] = matrix

    all_points = []
    all_colors = []
    for lidar_path in lidar_paths:
        frame_name = lidar_path.stem
        raw = np.fromfile(lidar_path, dtype=np.float32)
        if raw.size % 3:
            raise ValueError(f"LiDAR file is not XYZ float32: {lidar_path}")
        xyz_world = raw.reshape(-1, 3)
        if not len(xyz_world):
            continue

        # float32 is intentional: uint8 accumulation overflows for points seen
        # by more than one camera.
        rgb_sum = np.zeros((len(xyz_world), 3), dtype=np.float32)
        view_count = np.zeros(len(xyz_world), dtype=np.uint16)

        for camera in CAMERAS:
            image_path = scene_dir / "image" / camera / f"{frame_name}.jpg"
            pose_path = scene_dir / "cam2world" / camera / f"{frame_name}.txt"
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image: {image_path}")
            if not pose_path.is_file():
                raise FileNotFoundError(f"Missing camera pose: {pose_path}")

            image = np.asarray(Image.open(image_path).convert("RGB"))
            height, width = image.shape[:2]
            cam2world = np.loadtxt(pose_path, dtype=np.float64)
            if cam2world.shape != (4, 4):
                raise ValueError(f"Expected 4x4 pose at {pose_path}, got {cam2world.shape}")

            world2cam = np.linalg.inv(cam2world)
            xyz_camera = (
                world2cam[:3, :3] @ xyz_world.T + world2cam[:3, 3:4]
            ).T
            projected = (intrinsics[camera] @ xyz_camera.T).T
            depth = projected[:, 2]
            uv = np.divide(
                projected[:, :2],
                projected[:, 2:3],
                out=np.full_like(projected[:, :2], np.nan),
                where=projected[:, 2:3] != 0,
            )
            visible = (
                (depth > 0)
                & np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < height)
            )
            if np.any(visible):
                rgb_sum[visible] += _sample_rgb_bilinear(image, uv[visible])
                view_count[visible] += 1

        colored = view_count > 0
        if np.any(colored):
            all_points.append(xyz_world[colored])
            all_colors.append(rgb_sum[colored] / view_count[colored, None])

    if not all_points:
        raise RuntimeError(f"No colorized LiDAR points were produced for {scene_dir}")

    points = np.concatenate(all_points).astype(np.float32, copy=False)
    colors = (np.concatenate(all_colors) / 255.0).astype(np.float32, copy=False)
    np.savez(gt_path, points=points, colors=colors)
    count = export_points3d_ply(gt_path, ply_path)
    print(f"{scene_dir.name}: saved GT_points.npz and points3d.ply ({count:,} points)")
    return count


def extract_scene(scene: dict, data_root: Path, target_dir: Path, nusc, overwrite: bool) -> None:
    """Extract one nuScenes scene into the TALO directory layout."""

    from nuscenes.nuscenes import LidarPointCloud
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion

    scene_dir = target_dir / scene["name"]
    if overwrite and scene_dir.exists():
        shutil.rmtree(scene_dir)

    for directory in ("lidar", "ego", "intrinsic"):
        (scene_dir / directory).mkdir(parents=True, exist_ok=True)
    for camera in CAMERAS:
        (scene_dir / "image" / camera).mkdir(parents=True, exist_ok=True)
        (scene_dir / "cam2world" / camera).mkdir(parents=True, exist_ok=True)

    sample_token = scene["first_sample_token"]
    frame_id = 0
    while sample_token:
        sample = nusc.get("sample", sample_token)
        lidar_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        lidar_calib = nusc.get(
            "calibrated_sensor", lidar_data["calibrated_sensor_token"]
        )
        lidar2ego = transform_matrix(
            lidar_calib["translation"], Quaternion(lidar_calib["rotation"])
        )
        lidar_ego_pose = nusc.get("ego_pose", lidar_data["ego_pose_token"])
        ego2world = transform_matrix(
            lidar_ego_pose["translation"], Quaternion(lidar_ego_pose["rotation"])
        )

        lidar = LidarPointCloud.from_file(str(data_root / lidar_data["filename"]))
        lidar.transform(ego2world @ lidar2ego)
        xyz = lidar.points[:3].T.astype(np.float32, copy=False)
        bounds = np.array(
            [
                [-EGO_WIDTH / 2 - EGO_EPS, -EGO_LENGTH * 0.4 - EGO_EPS, -EGO_HEIGHT - EGO_EPS],
                [EGO_WIDTH / 2 + EGO_EPS, EGO_LENGTH * 0.6 + EGO_EPS, EGO_EPS],
            ],
            dtype=np.float32,
        )
        inside_ego = (xyz >= bounds[0]).all(axis=1) & (xyz <= bounds[1]).all(axis=1)
        xyz[~inside_ego].tofile(scene_dir / "lidar" / f"{frame_id:03d}.bin")

        for camera in CAMERAS:
            camera_data = nusc.get("sample_data", sample["data"][camera])
            source_image = Path(nusc.get_sample_data_path(camera_data["token"]))
            shutil.copy2(source_image, scene_dir / "image" / camera / f"{frame_id:03d}.jpg")

            camera_calib = nusc.get(
                "calibrated_sensor", camera_data["calibrated_sensor_token"]
            )
            cam2ego = transform_matrix(
                camera_calib["translation"], Quaternion(camera_calib["rotation"])
            )
            camera_ego_pose = nusc.get("ego_pose", camera_data["ego_pose_token"])
            camera_ego2world = transform_matrix(
                camera_ego_pose["translation"], Quaternion(camera_ego_pose["rotation"])
            )
            np.savetxt(
                scene_dir / "cam2world" / camera / f"{frame_id:03d}.txt",
                camera_ego2world @ cam2ego,
            )
            np.savetxt(
                scene_dir / "intrinsic" / f"{camera}.txt",
                np.asarray(camera_calib["camera_intrinsic"]),
            )

        frame_id += 1
        sample_token = sample["next"]

    print(f"{scene['name']}: extracted {frame_id} keyframes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract nuScenes keyframes to TALO format and build GT point clouds."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument(
        "--gt-only",
        action="store_true",
        help="Skip nuScenes extraction and only create GT_points.npz/points3d.ply.",
    )
    parser.add_argument(
        "--force-gt",
        action="store_true",
        help="Rebuild GT_points.npz even when it already exists.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete each selected output scene before full extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_names = list(dict.fromkeys(args.scenes))
    args.target_dir.mkdir(parents=True, exist_ok=True)

    if not args.gt_only:
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError as exc:
            raise SystemExit(
                "Full extraction requires nuscenes-devkit. Use the talo environment "
                "or run with --gt-only on data already extracted."
            ) from exc

        nusc = NuScenes(version=args.version, dataroot=str(args.data_root), verbose=True)
        selected = {scene["name"]: scene for scene in nusc.scene if scene["name"] in scene_names}
        missing = sorted(set(scene_names) - set(selected))
        if missing:
            raise ValueError(f"Scenes not found in {args.version}: {', '.join(missing)}")
        for scene_name in scene_names:
            extract_scene(
                selected[scene_name], args.data_root, args.target_dir, nusc, args.overwrite
            )

    total_points = 0
    for scene_name in scene_names:
        scene_dir = args.target_dir / scene_name
        if not scene_dir.is_dir():
            raise FileNotFoundError(f"Scene directory does not exist: {scene_dir}")
        total_points += build_scene_gt(
            scene_dir,
            force=(args.force_gt or not args.gt_only),
        )
    print(f"Done: {len(scene_names)} scene(s), {total_points:,} total GT points")


if __name__ == "__main__":
    main()
