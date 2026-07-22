#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from os.path import join
from pathlib import Path
import sys
from typing import List

import numpy as np
import open3d as o3d

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_vis_pcd_traj import (
    align_pred_cam2world_to_gt,
    apply_sim3_to_pcd,
    chamfer_distance_RMSE,
    construct_GT_points,
)


DEFAULT_CAMERA_ORDER = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")


def parse_camera_order(value: str) -> List[str]:
    cameras = [item.strip() for item in value.split(",") if item.strip()]
    if not cameras:
        raise argparse.ArgumentTypeError("camera order must contain at least one camera")
    return cameras


def load_pose_matrices(path: Path) -> np.ndarray:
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


def select_front_camera_poses(
    pred_dir: Path,
    poses_name: str,
    camera_order: List[str],
    front_camera: str,
) -> np.ndarray:
    poses_path = pred_dir / poses_name
    poses = load_pose_matrices(poses_path)

    if poses_name == "camera_poses.txt":
        return poses

    camera_count = len(camera_order)
    if poses.shape[0] % camera_count != 0:
        raise ValueError(
            f"pose count ({poses.shape[0]}) is not divisible by camera count ({camera_count}); "
            "check --camera_order"
        )
    if front_camera not in camera_order:
        raise ValueError(f"front camera '{front_camera}' not present in --camera_order")

    front_idx = camera_order.index(front_camera)
    return poses[front_idx::camera_count]


def load_point_cloud_as_o3d(pred_dir: Path, ply_name: str) -> o3d.geometry.PointCloud:
    ply_path = pred_dir / "pcd" / ply_name
    if not ply_path.exists():
        raise FileNotFoundError(f"point cloud not found: {ply_path}")

    pcd = o3d.io.read_point_cloud(str(ply_path))
    points = np.asarray(pcd.points, dtype=np.float64)
    colors = np.asarray(pcd.colors, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected point cloud shape (N, 3), got {points.shape}")

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if colors.size == 0:
        colors = np.ones((points.shape[0], 3), dtype=np.float64)
    else:
        if colors.shape != np.asarray(pcd.points).shape:
            raise ValueError(f"point/color shape mismatch: points={points.shape}, colors={colors.shape}")
        colors = colors[valid]
        if colors.max(initial=0.0) > 1.0:
            colors = np.clip(colors / 255.0, 0.0, 1.0)
        else:
            colors = np.clip(colors, 0.0, 1.0)

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(points)
    out.colors = o3d.utility.Vector3dVector(colors)
    return out


def load_gt_front_only(gt_path: str, front_camera: str, load_pcd: bool):
    frame_dir = Path(gt_path) / "cam2world" / front_camera
    pose_files = sorted(frame_dir.glob("*.txt"))
    if not pose_files:
        raise FileNotFoundError("no GT poses found for camera '{}' under {}".format(front_camera, frame_dir))

    cam2world = np.stack([np.loadtxt(str(path), dtype=np.float64) for path in pose_files], axis=0)

    if not load_pcd:
        return None, cam2world

    all_points, all_colors, _ = construct_GT_points(gt_path, cam_list=[front_camera])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)
    return pcd, cam2world


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate step-1 outputs directly without exporting to TALO folder format."
    )
    parser.add_argument("--GT", required=True, help="Ground-truth scene directory")
    parser.add_argument("--pred", required=True, help="Prediction directory from step 1")
    parser.add_argument("--eval_traj", action="store_true")
    parser.add_argument("--eval_pcd", action="store_true")
    parser.add_argument("--eval_traj_plot_path", default=None)
    parser.add_argument("--eval_traj_ply_path", default=None)
    parser.add_argument("--eval_traj_3d_plot_path", default=None)
    parser.add_argument("--traj_camera_scale", type=float, default=None)
    parser.add_argument("--traj_camera_stride", type=int, default=1)
    parser.add_argument("--max_error", type=float, default=10.0)
    parser.add_argument(
        "--camera_order",
        type=parse_camera_order,
        default=list(DEFAULT_CAMERA_ORDER),
        help="comma-separated flattened camera order used in camera_poses_all_views.txt",
    )
    parser.add_argument(
        "--front_camera",
        default="FRONT",
        help="camera from --camera_order used for trajectory evaluation",
    )
    parser.add_argument(
        "--poses_name",
        default="camera_poses_all_views.txt",
        help="pose text filename inside --pred; use camera_poses.txt if trajectory camera was already exported directly",
    )
    parser.add_argument(
        "--ply_name",
        default="combined_pcd.ply",
        help="point cloud filename inside --pred/pcd",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_dir = Path(args.pred).expanduser().resolve()

    if not args.eval_traj and not args.eval_pcd:
        raise ValueError("at least one of --eval_traj or --eval_pcd must be set")

    gt_pcd, gt_cam2world_ref = load_gt_front_only(
        gt_path=args.GT,
        front_camera=args.front_camera,
        load_pcd=args.eval_pcd,
    )

    pred_cam2world_ref = select_front_camera_poses(
        pred_dir=pred_dir,
        poses_name=args.poses_name,
        camera_order=args.camera_order,
        front_camera=args.front_camera,
    )

    eval_traj_plot_path = args.eval_traj_plot_path
    if eval_traj_plot_path is None and args.eval_traj:
        eval_traj_plot_path = join(args.pred, "eval_traj.png")
    eval_traj_ply_path = args.eval_traj_ply_path
    if eval_traj_ply_path is None and args.eval_traj:
        eval_traj_ply_path = join(args.pred, "eval_traj.ply")
    eval_traj_3d_plot_path = args.eval_traj_3d_plot_path

    R_a, t_a, s, _, traj_metrics = align_pred_cam2world_to_gt(
        gt_cam2world_ref,
        pred_cam2world_ref,
        visualize=False,
        save_plot_path=eval_traj_plot_path if args.eval_traj else None,
        save_ply_path=eval_traj_ply_path if args.eval_traj else None,
        save_3d_plot_path=eval_traj_3d_plot_path if args.eval_traj else None,
        camera_scale=args.traj_camera_scale,
        camera_stride=args.traj_camera_stride,
    )

    metrics = {
        "trajectory": traj_metrics,
    }

    if args.eval_pcd:
        pred_pcd = load_point_cloud_as_o3d(pred_dir, args.ply_name)
        pred_pcd = apply_sim3_to_pcd(pred_pcd, R_a, t_a, s)
        chamfer, acc, comp = chamfer_distance_RMSE(gt_pcd, pred_pcd, max_error=args.max_error)
        metrics["pcd_after_icp"] = {
            "acc": acc,
            "comp": comp,
            "chamfer": chamfer,
        }

    metrics_path = pred_dir / "eval_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=4)

    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
