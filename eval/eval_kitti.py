#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_vis_pcd_traj import align_pred_cam2world_to_gt, umeyama_alignment


def parse_camera_order(value: str) -> list[str]:
    cameras = [camera.strip() for camera in value.split(",") if camera.strip()]
    if not cameras:
        raise argparse.ArgumentTypeError("camera order must contain at least one camera")
    return cameras


def load_pose_matrices(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"pose file not found: {path}")

    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]

    if data.shape[1] == 12:
        poses_3x4 = data.reshape(-1, 3, 4)
        poses = np.repeat(np.eye(4, dtype=np.float64)[None], len(poses_3x4), axis=0)
        poses[:, :3, :] = poses_3x4
    elif data.shape[1] == 16:
        poses = data.reshape(-1, 4, 4)
    else:
        raise ValueError(f"expected 12 or 16 values per pose in {path}, got {data.shape[1]}")

    if not np.isfinite(poses).all():
        raise ValueError(f"poses contain NaN/Inf: {path}")
    return poses


def select_trajectory_camera(
    poses: np.ndarray,
    camera_order: list[str],
    trajectory_camera: str,
    poses_name: str,
) -> np.ndarray:
    if poses_name == "camera_poses.txt":
        return poses
    if trajectory_camera not in camera_order:
        raise ValueError(
            f"trajectory camera '{trajectory_camera}' is not in camera order {camera_order}"
        )
    if len(poses) % len(camera_order) != 0:
        raise ValueError(
            f"pose count {len(poses)} is not divisible by {len(camera_order)} cameras"
        )
    camera_idx = camera_order.index(trajectory_camera)
    return poses[camera_idx :: len(camera_order)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align a KITTI prediction trajectory to GT and write eval_traj.ply."
    )
    parser.add_argument("--GT", required=True, type=Path, help="KITTI pose file, e.g. data/kitti/poses/07.txt")
    parser.add_argument("--pred", required=True, type=Path, help="VGGT-Long scene output directory")
    parser.add_argument("--camera_order", type=parse_camera_order, default=parse_camera_order("image_2,image_3"))
    parser.add_argument("--traj_camera", default="image_2")
    parser.add_argument("--poses_name", default="camera_poses_all_views.txt")
    parser.add_argument("--eval_traj_ply_path", type=Path, default=None)
    parser.add_argument("--eval_plot_path", type=Path, default=None)
    parser.add_argument("--metrics_path", type=Path, default=None)
    parser.add_argument("--traj_camera_scale", type=float, default=None)
    parser.add_argument("--traj_camera_stride", type=int, default=10)
    return parser.parse_args()


def align_centers_umeyama(gt_poses: np.ndarray, pred_poses: np.ndarray) -> np.ndarray:
    gt_centers = gt_poses[:, :3, 3]
    pred_centers = pred_poses[:, :3, 3]
    scale, rotation, translation = umeyama_alignment(
        pred_centers,
        gt_centers,
        with_scale=True,
    )
    return (scale * (rotation @ pred_centers.T)).T + translation


def save_trajectory_comparison(
    path: Path,
    gt_centers: np.ndarray,
    pred_centers: np.ndarray,
    position_errors: np.ndarray,
    ate_rmse: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (trajectory_axis, error_axis) = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        gridspec_kw={"width_ratios": (1.65, 1.0)},
    )

    trajectory_axis.plot(
        gt_centers[:, 0],
        gt_centers[:, 2],
        color="#2563eb",
        linewidth=2.0,
        label="Ground truth",
    )
    trajectory_axis.plot(
        pred_centers[:, 0],
        pred_centers[:, 2],
        color="#dc2626",
        linewidth=1.6,
        label="Prediction (Sim(3) aligned)",
    )
    residual_stride = max(1, len(gt_centers) // 120)
    for frame in range(0, len(gt_centers), residual_stride):
        trajectory_axis.plot(
            (gt_centers[frame, 0], pred_centers[frame, 0]),
            (gt_centers[frame, 2], pred_centers[frame, 2]),
            color="#94a3b8",
            linewidth=0.45,
            alpha=0.55,
            zorder=0,
        )
    trajectory_axis.scatter(
        gt_centers[0, 0], gt_centers[0, 2], color="#2563eb", marker="o", s=55, label="Start"
    )
    trajectory_axis.scatter(
        gt_centers[-1, 0], gt_centers[-1, 2], color="#2563eb", marker="x", s=65, label="End"
    )
    trajectory_axis.set_title(f"KITTI trajectory comparison · ATE RMSE = {ate_rmse:.3f} m")
    trajectory_axis.set_xlabel("World X (m)")
    trajectory_axis.set_ylabel("World Z (m)")
    trajectory_axis.axis("equal")
    trajectory_axis.grid(True, alpha=0.3)
    trajectory_axis.legend(fontsize=8)

    frames = np.arange(len(position_errors))
    error_axis.plot(frames, position_errors, color="#f97316", linewidth=1.2)
    error_axis.axhline(
        ate_rmse,
        color="#7c3aed",
        linestyle="--",
        linewidth=1.2,
        label=f"ATE RMSE {ate_rmse:.3f} m",
    )
    error_axis.set_title("Per-frame translation error")
    error_axis.set_xlabel("Frame")
    error_axis.set_ylabel("Error (m)")
    error_axis.grid(True, alpha=0.3)
    error_axis.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    gt_poses = load_pose_matrices(args.GT.expanduser().resolve())

    pred_dir = args.pred.expanduser().resolve()
    pred_path = pred_dir / args.poses_name
    pred_all_views = load_pose_matrices(pred_path)
    pred_poses = select_trajectory_camera(
        pred_all_views,
        args.camera_order,
        args.traj_camera,
        args.poses_name,
    )

    frame_count = min(len(gt_poses), len(pred_poses))
    if frame_count < 3:
        raise ValueError(f"need at least 3 common poses, got {frame_count}")
    if len(gt_poses) != len(pred_poses):
        print(
            f"[eval_kitti] pose count differs: GT={len(gt_poses)}, pred={len(pred_poses)}; "
            f"using the first {frame_count} poses"
        )
    gt_poses = gt_poses[:frame_count]
    pred_poses = pred_poses[:frame_count]

    output_path = (
        args.eval_traj_ply_path.expanduser().resolve()
        if args.eval_traj_ply_path is not None
        else pred_dir / "eval_traj.ply"
    )
    align_pred_cam2world_to_gt(
        gt_poses,
        pred_poses,
        return_metrics=False,
        visualize=False,
        save_ply_path=str(output_path),
        camera_scale=args.traj_camera_scale,
        camera_stride=args.traj_camera_stride,
    )
    aligned_pred_centers = align_centers_umeyama(gt_poses, pred_poses)
    gt_centers = gt_poses[:, :3, 3]
    position_errors = np.linalg.norm(aligned_pred_centers - gt_centers, axis=1)
    ate_rmse = float(np.sqrt(np.mean(position_errors ** 2)))
    metrics = {
        "frames": int(frame_count),
        "ATE_RMSE_m": ate_rmse,
        "mean_translation_error_m": float(np.mean(position_errors)),
        "median_translation_error_m": float(np.median(position_errors)),
        "max_translation_error_m": float(np.max(position_errors)),
    }
    metrics_path = (
        args.metrics_path.expanduser().resolve()
        if args.metrics_path is not None
        else pred_dir / "evaluation_metrics.json"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    plot_path = (
        args.eval_plot_path.expanduser().resolve()
        if args.eval_plot_path is not None
        else pred_dir / "trajectory_gt_pred.png"
    )
    save_trajectory_comparison(
        plot_path,
        gt_centers,
        aligned_pred_centers,
        position_errors,
        ate_rmse,
    )
    print(f"[eval_kitti] ATE RMSE: {ate_rmse:.6f} m")
    print(f"[eval_kitti] wrote metrics to {metrics_path}")
    print(f"[eval_kitti] wrote trajectory plot to {plot_path}")
    print(
        f"[eval_kitti] wrote GT and aligned {args.traj_camera} trajectories "
        f"({frame_count} frames) to {output_path}"
    )


if __name__ == "__main__":
    main()
