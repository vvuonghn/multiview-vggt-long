#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")

import numpy as np
import open3d as o3d
import yaml
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_vis_pcd_traj import (
    align_pred_cam2world_to_gt,
    apply_sim3_to_pcd,
    construct_GT_points,
)


DEFAULT_CAMERA_ORDER = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")


def parse_camera_list(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        cameras = [item.strip() for item in value.split(",") if item.strip()]
    else:
        cameras = [str(item).strip() for item in value if str(item).strip()]
    if not cameras:
        raise argparse.ArgumentTypeError("camera list must contain at least one camera")
    return cameras


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def resolve_workers(workers: int | None) -> int:
    if workers is None or workers <= 0:
        return cpu_count()
    return workers


def load_yaml_config(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    inherit_from = config.get("inherit_from")
    if inherit_from:
        inherit_path = Path(inherit_from)
        if not inherit_path.is_absolute():
            inherit_path = REPO_ROOT / inherit_path
        base = load_yaml_config(inherit_path)
        update_recursive(base, config)
        return base
    return config


def update_recursive(base: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            update_recursive(base[key], value)
        else:
            base[key] = value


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


def select_trajectory_camera_poses(
    pred_dir: Path,
    poses_name: str,
    camera_order: list[str],
    traj_camera: str,
) -> np.ndarray:
    poses_path = pred_dir / poses_name
    if not poses_path.exists() and poses_name == "camera_poses_all_views.txt":
        poses_path = pred_dir / "camera_poses.txt"

    poses = load_pose_matrices(poses_path)
    if poses_path.name == "camera_poses.txt":
        return poses

    camera_count = len(camera_order)
    if poses.shape[0] % camera_count != 0:
        raise ValueError(
            f"pose count ({poses.shape[0]}) is not divisible by camera count ({camera_count}); "
            "check --camera_order or --config"
        )
    if traj_camera not in camera_order:
        raise ValueError(f"trajectory camera '{traj_camera}' is not present in camera order {camera_order}")

    traj_idx = camera_order.index(traj_camera)
    return poses[traj_idx::camera_count]


def load_gt_poses(gt_dir: Path, camera: str) -> np.ndarray:
    pose_dir = gt_dir / "cam2world" / camera
    pose_files = sorted(pose_dir.glob("*.txt"))
    if not pose_files:
        raise FileNotFoundError(f"no GT poses found under {pose_dir}")
    return np.stack([np.loadtxt(path, dtype=np.float64) for path in pose_files], axis=0)


def load_gt_point_cloud(gt_dir: Path, gt_cameras: list[str]) -> o3d.geometry.PointCloud:
    points, colors, _ = construct_GT_points(str(gt_dir), cam_list=gt_cameras)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def load_pred_point_cloud(pred_dir: Path, ply_name: str) -> o3d.geometry.PointCloud:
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
            colors = colors / 255.0
        colors = np.clip(colors, 0.0, 1.0)

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(points)
    out.colors = o3d.utility.Vector3dVector(colors)
    return out


def chamfer_distance_talo_metrics(
    gt_pcd: o3d.geometry.PointCloud,
    pred_pcd: o3d.geometry.PointCloud,
    max_error: float,
    workers: int,
) -> tuple[float, float, float]:
    gt_points = np.asarray(gt_pcd.points, dtype=np.float64)
    pred_points = np.asarray(pred_pcd.points, dtype=np.float64)
    if gt_points.size == 0:
        raise ValueError("GT point cloud is empty")
    if pred_points.size == 0:
        raise ValueError("pred point cloud is empty")

    gt_tree = cKDTree(gt_points)
    pred_tree = cKDTree(pred_points)

    acc_dist, _ = gt_tree.query(pred_points, k=1, workers=workers)
    comp_dist, _ = pred_tree.query(gt_points, k=1, workers=workers)
    acc_dist = np.clip(acc_dist, 0.0, max_error)
    comp_dist = np.clip(comp_dist, 0.0, max_error)

    acc = float(np.mean(acc_dist))
    comp = float(np.mean(comp_dist))
    chamfer = 0.5 * acc + 0.5 * comp
    return chamfer, acc, comp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Waymo multiview-vggt-long outputs directly from PLY and pose TXT."
    )
    parser.add_argument("--GT", required=True, type=Path, help="Waymo GT scene directory")
    parser.add_argument("--pred", required=True, type=Path, help="Run directory containing pcd/combined_pcd.ply")
    parser.add_argument(
        "--report_dir",
        type=Path,
        default=None,
        help="Directory for eval_traj.png, eval_traj.ply, and eval_metrics.json; defaults to --pred.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional config with Model.camera_order/traj_camera")
    parser.add_argument("--eval_pcd", action="store_true")
    parser.add_argument("--eval_traj", action="store_true")
    parser.add_argument(
        "--eval_all_cameras",
        action="store_true",
        help=(
            "Evaluate every camera in --camera_order and add trajectory_by_camera "
            "and trajectory_mean to the metrics JSON. The primary trajectory entry "
            "remains --traj_camera for backward compatibility."
        ),
    )
    parser.add_argument("--eval_traj_plot_path", default=None)
    parser.add_argument("--eval_traj_ply_path", default=None)
    parser.add_argument("--eval_traj_3d_plot_path", default=None)
    parser.add_argument("--traj_camera_scale", type=float, default=None)
    parser.add_argument("--traj_camera_stride", type=int, default=1)
    parser.add_argument("--max_error", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=None, help="CPU workers for KD-tree query; default uses all CPUs")
    parser.add_argument("--poses_name", default="camera_poses_all_views.txt")
    parser.add_argument("--ply_name", default="combined_pcd.ply")
    parser.add_argument("--camera_order", type=parse_camera_list, default=None)
    parser.add_argument("--traj_camera", default=None)
    parser.add_argument(
        "--gt_cameras",
        type=parse_camera_list,
        default=None,
        help="GT cameras used to build GT_points.npz when cache is absent; default uses all Waymo cameras",
    )
    parser.add_argument("--metrics_name", default="eval_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.eval_pcd and not args.eval_traj:
        raise ValueError("at least one of --eval_pcd or --eval_traj must be set")

    gt_dir = args.GT.expanduser().resolve()
    pred_dir = args.pred.expanduser().resolve()
    report_dir = (
        args.report_dir.expanduser().resolve()
        if args.report_dir is not None
        else pred_dir
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    config = load_yaml_config(args.config.expanduser().resolve() if args.config else None).get("Model", {})

    camera_order = args.camera_order or parse_camera_list(config.get("camera_order", DEFAULT_CAMERA_ORDER))
    traj_camera = args.traj_camera or config.get("traj_camera", "FRONT")
    gt_cameras = args.gt_cameras or list(DEFAULT_CAMERA_ORDER)
    workers = resolve_workers(args.workers)

    print(f"Using {workers} CPU worker(s) for point-cloud nearest-neighbor queries.")

    gt_cam2world = load_gt_poses(gt_dir, traj_camera)
    pred_cam2world = select_trajectory_camera_poses(
        pred_dir=pred_dir,
        poses_name=args.poses_name,
        camera_order=camera_order,
        traj_camera=traj_camera,
    )
    print(f"Trajectory visualization uses only camera: {traj_camera}")

    eval_traj_plot_path = args.eval_traj_plot_path
    if eval_traj_plot_path is None and args.eval_traj:
        eval_traj_plot_path = str(report_dir / "eval_traj.png")
    eval_traj_ply_path = args.eval_traj_ply_path
    if eval_traj_ply_path is None and args.eval_traj:
        eval_traj_ply_path = str(report_dir / "eval_traj.ply")
    eval_traj_3d_plot_path = args.eval_traj_3d_plot_path

    R_a, t_a, s, _, traj_metrics = align_pred_cam2world_to_gt(
        gt_cam2world,
        pred_cam2world,
        visualize=False,
        save_plot_path=eval_traj_plot_path if args.eval_traj else None,
        save_ply_path=eval_traj_ply_path if args.eval_traj else None,
        save_3d_plot_path=eval_traj_3d_plot_path if args.eval_traj else None,
        camera_scale=args.traj_camera_scale,
        camera_stride=args.traj_camera_stride,
    )

    metrics = {"trajectory": traj_metrics}

    if args.eval_traj and args.eval_all_cameras:
        trajectory_by_camera = {}
        for camera in camera_order:
            if camera == traj_camera:
                camera_metrics = traj_metrics
            else:
                camera_gt = load_gt_poses(gt_dir, camera)
                camera_pred = select_trajectory_camera_poses(
                    pred_dir=pred_dir,
                    poses_name=args.poses_name,
                    camera_order=camera_order,
                    traj_camera=camera,
                )
                _, _, _, _, camera_metrics = align_pred_cam2world_to_gt(
                    camera_gt,
                    camera_pred,
                    visualize=False,
                    save_plot_path=None,
                    save_ply_path=None,
                    save_3d_plot_path=None,
                    camera_scale=args.traj_camera_scale,
                    camera_stride=args.traj_camera_stride,
                )
            trajectory_by_camera[camera] = camera_metrics

        metric_names = ("ATE_RMSE", "RTE_RMSE", "RRE_RMSE")
        metrics["trajectory_by_camera"] = trajectory_by_camera
        metrics["trajectory_mean"] = {
            name: float(np.mean([
                camera_metrics[name]
                for camera_metrics in trajectory_by_camera.values()
            ]))
            for name in metric_names
        }

    if args.eval_pcd:
        gt_pcd = load_gt_point_cloud(gt_dir, gt_cameras)
        pred_pcd = load_pred_point_cloud(pred_dir, args.ply_name)
        print(f"Total GT points: {len(gt_pcd.points)}")
        print(f"Total pred points: {len(pred_pcd.points)}")
        pred_pcd = apply_sim3_to_pcd(pred_pcd, R_a, t_a, s)
        chamfer, acc, comp = chamfer_distance_talo_metrics(
            gt_pcd=gt_pcd,
            pred_pcd=pred_pcd,
            max_error=args.max_error,
            workers=workers,
        )
        metrics["pcd_after_icp"] = {
            "acc": acc,
            "comp": comp,
            "chamfer": chamfer,
        }

    metrics_path = report_dir / args.metrics_name
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=4)

    print(json.dumps(metrics, indent=4))
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()
