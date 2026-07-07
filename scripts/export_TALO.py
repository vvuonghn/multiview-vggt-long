#!/usr/bin/env python3
"""
Export multiview-vggt-long outputs to the folder format expected by TALO eval.

Expected input directory:
  input_dir/
    camera_poses.txt          # one flattened 4x4 cam2world matrix per image
    pcd/combined_pcd.ply      # merged predicted point cloud

Written output directory:
  output_dir/
    FRONT/
      000.npz                 # contains key "pose", shape (4, 4)
      001.npz
      ...
    tps_fitted_points.npz     # contains "world_points_tps" and "colors"

TALO's current trajectory eval uses only the first Waymo camera folder, FRONT.
Point-cloud eval reads tps_fitted_points.npz when it exists in the prediction
directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


DEFAULT_CAMERA_ORDER = ("front_left", "front", "front_right", "side_right", "side_left")
DEFAULT_TALO_CAMERA_NAMES = {
    "front": "FRONT",
    "front_left": "FRONT_LEFT",
    "front_right": "FRONT_RIGHT",
    "side_left": "SIDE_LEFT",
    "side_right": "SIDE_RIGHT",
}


def parse_camera_order(value: str) -> list[str]:
    if isinstance(value, (list, tuple)):
        cameras = [str(item).strip() for item in value if str(item).strip()]
        if not cameras:
            raise argparse.ArgumentTypeError("camera order must contain at least one camera")
        return cameras
    cameras = [item.strip() for item in value.split(",") if item.strip()]
    if not cameras:
        raise argparse.ArgumentTypeError("camera order must contain at least one camera")
    return cameras


def load_yaml_config(path: Path) -> dict:
    with path.open("r") as f:
        config = yaml.safe_load(f) or {}

    inherit_from = config.get("inherit_from")
    if inherit_from:
        inherit_path = Path(inherit_from)
        if not inherit_path.is_absolute():
            inherit_path = Path.cwd() / inherit_path
        base_config = load_yaml_config(inherit_path)
        update_recursive(base_config, config)
        return base_config
    return config


def update_recursive(base: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            update_recursive(base[key], value)
        else:
            base[key] = value


def load_poses(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"camera poses not found: {path}")

    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != 16:
        raise ValueError(f"expected 16 values per pose in {path}, got shape {data.shape}")

    poses = data.reshape(-1, 4, 4)
    if not np.isfinite(poses).all():
        raise ValueError(f"camera poses contain NaN/Inf: {path}")
    return poses


def write_pose_npz(
    poses: np.ndarray,
    output_dir: Path,
    camera_order: list[str],
    export_all_cameras: bool,
    front_camera: str,
) -> int:
    camera_count = len(camera_order)
    if poses.shape[0] % camera_count != 0:
        raise ValueError(
            f"pose count ({poses.shape[0]}) is not divisible by camera count ({camera_count}); "
            "check --camera_order"
        )

    cameras_to_export = camera_order if export_all_cameras else [front_camera]
    missing = [camera for camera in cameras_to_export if camera not in camera_order]
    if missing:
        raise ValueError(f"camera(s) not present in --camera_order: {missing}")

    timestep_count = poses.shape[0] // camera_count
    for camera in cameras_to_export:
        camera_index = camera_order.index(camera)
        talo_name = DEFAULT_TALO_CAMERA_NAMES.get(camera, camera.upper())
        camera_dir = output_dir / talo_name
        camera_dir.mkdir(parents=True, exist_ok=True)

        camera_poses = poses[camera_index::camera_count]
        if camera_poses.shape[0] != timestep_count:
            raise RuntimeError(f"unexpected pose count for {camera}: {camera_poses.shape[0]}")

        for frame_idx, pose in enumerate(camera_poses):
            np.savez(camera_dir / f"{frame_idx:03d}.npz", pose=pose)

    return timestep_count


def load_point_cloud(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not ply_path.exists():
        raise FileNotFoundError(f"point cloud not found: {ply_path}")

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("open3d is required to read combined_pcd.ply") from exc

    pcd = o3d.io.read_point_cloud(str(ply_path))
    points = np.asarray(pcd.points, dtype=np.float64)
    colors = np.asarray(pcd.colors)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected point cloud shape (N, 3), got {points.shape}")
    if colors.size == 0:
        colors_u8 = np.full((points.shape[0], 3), 255, dtype=np.uint8)
    else:
        if colors.shape != points.shape:
            raise ValueError(f"point/color shape mismatch: points={points.shape}, colors={colors.shape}")
        if colors.max(initial=0.0) <= 1.0:
            colors_u8 = np.clip(np.rint(colors * 255.0), 0, 255).astype(np.uint8)
        else:
            colors_u8 = np.clip(np.rint(colors), 0, 255).astype(np.uint8)

    valid = np.isfinite(points).all(axis=1)
    return points[valid], colors_u8[valid]


def write_talo_point_cloud(input_dir: Path, output_dir: Path, ply_name: str) -> int:
    points, colors = load_point_cloud(input_dir / "pcd" / ply_name)
    np.savez(output_dir / "tps_fitted_points.npz", world_points_tps=points, colors=colors)
    return points.shape[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export multiview-vggt-long results to TALO eval format."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        type=Path,
        help="multiview-vggt-long run directory containing camera_poses.txt and pcd/combined_pcd.ply",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=Path,
        help="directory to write eval files",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="optional config path. Uses Model.camera_order and Model.traj_camera as defaults",
    )
    parser.add_argument(
        "--camera_order",
        type=parse_camera_order,
        default=None,
        help="comma-separated flattened camera order used by multiview-vggt-long. Overrides config",
    )
    parser.add_argument(
        "--front_camera",
        default=None,
        help="camera from --camera_order to export as TALO FRONT for trajectory eval. Overrides config",
    )
    parser.add_argument(
        "--export_all_cameras",
        action="store_true",
        help="also export non-FRONT camera pose folders",
    )
    parser.add_argument(
        "--poses_name",
        default="camera_poses.txt",
        help="pose text filename inside --input_dir",
    )
    parser.add_argument(
        "--ply_name",
        default="combined_pcd.ply",
        help="point cloud filename inside --input_dir/pcd",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config = {}
    if args.config is not None:
        model_config = load_yaml_config(args.config.expanduser().resolve()).get("Model", {})

    camera_order = (
        args.camera_order
        if args.camera_order is not None
        else parse_camera_order(model_config.get("camera_order", DEFAULT_CAMERA_ORDER))
    )
    front_camera = (
        args.front_camera
        if args.front_camera is not None
        else model_config.get("traj_camera", "front")
    )

    poses = load_poses(input_dir / args.poses_name)
    timesteps = write_pose_npz(
        poses=poses,
        output_dir=output_dir,
        camera_order=camera_order,
        export_all_cameras=args.export_all_cameras,
        front_camera=front_camera,
    )
    point_count = write_talo_point_cloud(input_dir, output_dir, args.ply_name)

    print(f"Wrote TALO eval directory: {output_dir}")
    print(f"Pose timesteps: {timesteps}")
    print(f"Point count: {point_count}")

if __name__ == "__main__":
    main()

# python scripts/export_TALO.py --input_dir /home/vuongho/workplace/multiview-vggt-long/exps/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_1.0_image_sampleby5/2026-06-17-03-35-20 --output_dir /home/vuongho/workplace/multiview-vggt-long/exps/TALO/data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_1.0_image_sampleby5-tps/2026-06-17-02-40-21
