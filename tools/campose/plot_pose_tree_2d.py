#!/usr/bin/env python3
"""Plot GT and Sim3-aligned predicted trajectories with a position-error heatmap."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np


WAYMO_CAMERAS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
NUSCENES_CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_BACK_LEFT", "CAM_BACK",
    "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT",
)
CAMERA_COLORS = {
    "FRONT": "#ffbe00",
    "FRONT_LEFT": "#22c9ad",
    "FRONT_RIGHT": "#b77ae8",
    "SIDE_LEFT": "#ef4136",
    "SIDE_RIGHT": "#075ed8",
    "CAM_FRONT": "#ffbe00",
    "CAM_FRONT_LEFT": "#22c9ad",
    "CAM_BACK_LEFT": "#ef4136",
    "CAM_BACK": "#777777",
    "CAM_BACK_RIGHT": "#075ed8",
    "CAM_FRONT_RIGHT": "#b77ae8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pose-path", type=Path,
        help="Plot one camera_poses_all_views.txt file instead of scanning --pose-root.",
    )
    parser.add_argument(
        "--pose-root", type=Path,
        default=Path(__file__).resolve().parent / "Pose",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        help="GT scene directory. Only valid with --pose-path.",
    )
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--angle-deg", type=float, default=200.0,
        help="Top-down rotation in degrees: positive is counterclockwise, negative is clockwise.",
    )
    parser.add_argument(
        "--show-cameras", action="store_true",
        help="Draw each camera's projected +Z viewing direction as a colored arrow.",
    )
    parser.add_argument(
        "--camera-step", type=int, default=2,
        help="Draw camera arrows every N timestamps (default: 2).",
    )
    parser.add_argument(
        "--camera-arrow-length", type=float, default=6.0,
        help="Camera direction-arrow length in plot meters (default: 6).",
    )
    return parser.parse_args()


def load_prediction(path: Path, camera_count: int) -> np.ndarray:
    poses = np.loadtxt(path, dtype=np.float64).reshape(-1, 4, 4)
    if len(poses) % camera_count:
        raise ValueError(f"Pose count in {path} is not divisible by {camera_count}")
    return poses.reshape(-1, camera_count, 4, 4)


def load_gt_front(gt_dir: Path, front_camera: str) -> np.ndarray:
    paths = sorted((gt_dir / "cam2world" / front_camera).glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"No GT poses for {front_camera} in {gt_dir}")
    return np.stack([np.loadtxt(path, dtype=np.float64) for path in paths])


def estimate_sim3(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    variance = np.mean(np.sum(source_centered**2, axis=1))
    if variance <= 1e-15:
        raise ValueError("Prediction trajectory has zero variance")
    scale = float(np.sum(singular_values * np.diag(correction)) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def resample_positions(positions: np.ndarray, output_count: int) -> np.ndarray:
    """Linearly synchronize a trajectory to uniformly spaced normalized timestamps."""
    positions = np.asarray(positions, dtype=np.float64)
    if len(positions) == output_count:
        return positions.copy()
    source_time = np.linspace(0.0, 1.0, len(positions))
    output_time = np.linspace(0.0, 1.0, output_count)
    return np.column_stack(
        [np.interp(output_time, source_time, positions[:, axis]) for axis in range(3)]
    )


def set_equal_limits(ax, *point_sets: np.ndarray) -> None:
    points = np.vstack(point_sets)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = (lower + upper) / 2.0
    span = max(float(np.max(upper - lower)), 1.0) * 1.10
    ax.set_xlim(center[0] - span / 2.0, center[0] + span / 2.0)
    ax.set_ylim(center[1] - span / 2.0, center[1] + span / 2.0)
    ax.set_aspect("equal", adjustable="box")


def position_errors(pose_path: Path, gt_dir: Path, cameras: tuple[str, ...]) -> np.ndarray:
    prediction = load_prediction(pose_path, len(cameras))[:, 0]
    ground_truth = load_gt_front(gt_dir, cameras[0])
    pred_xyz = prediction[:, :3, 3]
    gt_xyz = ground_truth[:, :3, 3]
    gt_synchronized = resample_positions(gt_xyz, len(pred_xyz))
    scale, rotation, translation = estimate_sim3(pred_xyz, gt_synchronized)
    pred_aligned = scale * (pred_xyz @ rotation.T) + translation
    return np.linalg.norm(pred_aligned - gt_synchronized, axis=1)


def render_one(
    pose_path: Path,
    gt_dir: Path,
    cameras: tuple[str, ...],
    dpi: int,
    color_range: tuple[float, float] | None = None,
    angle_deg: float = 200.0,
    show_cameras: bool = False,
    camera_step: int = 2,
    camera_arrow_length: float = 6.0,
) -> Path:
    if camera_step <= 0:
        raise ValueError("--camera-step must be greater than zero")
    if camera_arrow_length <= 0:
        raise ValueError("--camera-arrow-length must be greater than zero")

    prediction_all = load_prediction(pose_path, len(cameras))
    prediction = prediction_all[:, 0]
    ground_truth = load_gt_front(gt_dir, cameras[0])

    pred_xyz = prediction[:, :3, 3]
    gt_xyz = ground_truth[:, :3, 3]
    gt_synchronized = resample_positions(gt_xyz, len(pred_xyz))
    scale, rotation, translation = estimate_sim3(pred_xyz, gt_synchronized)
    pred_aligned = scale * (pred_xyz @ rotation.T) + translation
    error = np.linalg.norm(pred_aligned - gt_synchronized, axis=1)

    # Recenter only for readable axes; both trajectories receive the same shift.
    origin = gt_xyz[0].copy()
    gt_xy = (gt_xyz - origin)[:, :2]
    pred_xy = (pred_aligned - origin)[:, :2]

    # Keep the native left/right orientation and rotate the top-down view so
    # the true chronological start (the first stored pose) appears at bottom.
    # 200 degrees CCW is the accepted 225-degree view rotated another
    # 25 degrees clockwise.
    angle = np.deg2rad(angle_deg)
    rotation_2d = np.array(
        ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))),
        dtype=np.float64,
    )
    gt_xy = gt_xy @ rotation_2d.T
    pred_xy = pred_xy @ rotation_2d.T

    camera_xy = None
    camera_directions_xy = None
    camera_tips_xy = None
    if show_cameras:
        # Pose matrices are camera-to-world and local +Z is the optical axis.
        aligned_camera_centers = (
            scale * np.einsum("ij,tcj->tci", rotation, prediction_all[:, :, :3, 3])
            + translation
        )
        aligned_camera_rotations = np.einsum(
            "ij,tcjk->tcik", rotation, prediction_all[:, :, :3, :3]
        )
        camera_xy = (aligned_camera_centers - origin)[..., :2] @ rotation_2d.T
        camera_directions_xy = aligned_camera_rotations[..., :2, 2] @ rotation_2d.T
        projected_norm = np.linalg.norm(camera_directions_xy, axis=-1, keepdims=True)
        camera_directions_xy = camera_directions_xy / np.maximum(projected_norm, 1e-12)
        camera_tips_xy = camera_xy + camera_arrow_length * camera_directions_xy
    segments = np.stack((pred_xy[:-1], pred_xy[1:]), axis=1)
    segment_error = 0.5 * (error[:-1] + error[1:])
    if color_range is None:
        color_min, color_max = float(error.min()), float(error.max())
    else:
        color_min, color_max = color_range
    if color_max <= color_min:
        color_max = color_min + 1e-9
    norm = Normalize(vmin=color_min, vmax=color_max)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 16,
        "axes.titlesize": 22,
        "axes.labelsize": 20,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
    })
    fig, ax = plt.subplots(figsize=(8.8, 7.0), facecolor="white")
    ax.plot(
        gt_xy[:, 0], gt_xy[:, 1],
        color="#8e8e8e", linestyle=(0, (6, 4)), linewidth=3.0,
        label="Ground Truth", zorder=1,
    )
    heat_line = LineCollection(
        segments, cmap="jet", norm=norm, linewidths=3.5,
        capstyle="round", joinstyle="round", zorder=3,
    )
    heat_line.set_array(segment_error)
    ax.add_collection(heat_line)
    if show_cameras:
        frame_ids = np.arange(0, len(prediction_all), camera_step)
        if frame_ids[-1] != len(prediction_all) - 1:
            frame_ids = np.append(frame_ids, len(prediction_all) - 1)
        for camera_idx, camera_name in enumerate(cameras):
            starts = camera_xy[frame_ids, camera_idx]
            directions = camera_directions_xy[frame_ids, camera_idx]
            ax.quiver(
                starts[:, 0], starts[:, 1],
                directions[:, 0] * camera_arrow_length,
                directions[:, 1] * camera_arrow_length,
                angles="xy", scale_units="xy", scale=1.0,
                color=CAMERA_COLORS[camera_name], alpha=0.82,
                width=0.0042, headwidth=4.0, headlength=5.0,
                headaxislength=4.2, zorder=4,
            )
    # Start/end notation is shared by reference and prediction. Draw the same
    # symbol on both trajectories and keep only one legend entry per endpoint.
    # Pose files are chronological: first pose is Start, last pose is End.
    for trajectory_xy in (gt_xy, pred_xy):
        ax.scatter(
            trajectory_xy[0, 0], trajectory_xy[0, 1], s=48, marker="o",
            facecolor="white", edgecolor="black", linewidth=1.3, zorder=5,
        )
        ax.scatter(
            trajectory_xy[-1, 0], trajectory_xy[-1, 1], s=60, marker="X",
            facecolor="#222222", edgecolor="white", linewidth=0.65, zorder=5,
        )
    limit_sets = [gt_xy, pred_xy]
    if show_cameras:
        limit_sets.append(camera_tips_xy.reshape(-1, 2))
    set_equal_limits(ax, *limit_sets)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, color="#c7c7c7", linewidth=0.8, alpha=0.72)
    legend_handles = [
        Line2D([0], [0], color="#8e8e8e", linestyle=(0, (6, 4)), linewidth=3.0, label="Ground Truth"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor="black", markersize=7, label="Start"),
        Line2D([0], [0], marker="X", linestyle="none", markerfacecolor="#222222",
               markeredgecolor="white", markersize=8, label="End"),
    ]
    endpoint_legend = ax.legend(
        handles=legend_handles, loc="upper right", frameon=True,
        framealpha=0.92, fontsize=14,
    )
    if show_cameras:
        ax.add_artist(endpoint_legend)
        camera_handles = [
            Line2D([0], [0], color=CAMERA_COLORS[name], linewidth=2.5, label=name)
            for name in cameras
        ]
        ax.legend(
            handles=camera_handles, title="Camera viewing direction",
            loc="lower left", ncol=2, frameon=True, framealpha=0.92,
            fontsize=8.5, title_fontsize=9.5,
        )
    colorbar = fig.colorbar(heat_line, ax=ax, pad=0.045, fraction=0.055)
    colorbar.ax.tick_params(labelsize=16)
    colorbar.set_ticks(np.linspace(color_min, color_max, 3))
    colorbar.ax.set_yticklabels(
        [f"{value:.3f}" for value in np.linspace(color_min, color_max, 3)]
    )
    fig.tight_layout()

    output = pose_path.parent / "trajectory_heatmap_2d.png"
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    if args.gt_dir is not None and args.pose_path is None:
        raise ValueError("--gt-dir requires --pose-path")
    if args.pose_path is not None:
        pose_paths = [args.pose_path.resolve()]
        if not pose_paths[0].is_file():
            raise FileNotFoundError(f"Pose file not found: {pose_paths[0]}")
    else:
        pose_paths = sorted(args.pose_root.resolve().glob("*/*/*/camera_poses_all_views.txt"))
    if not pose_paths:
        raise FileNotFoundError(f"No pose files below {args.pose_root}")

    repo = Path(__file__).resolve().parents[2]
    for index, pose_path in enumerate(pose_paths, start=1):
        dataset, scene, method = pose_path.parts[-4:-1]
        if dataset == "waymo":
            cameras = WAYMO_CAMERAS
            default_gt_dir = repo / "data" / "waymo" / scene
        elif dataset == "nuscenes":
            cameras = NUSCENES_CAMERAS
            default_gt_dir = repo / "data" / "nuscenes" / scene
        else:
            raise ValueError(f"Unsupported dataset directory: {dataset}")
        gt_dir = args.gt_dir.resolve() if args.gt_dir else default_gt_dir
        output = render_one(
            pose_path, gt_dir, cameras, args.dpi,
            angle_deg=args.angle_deg,
            show_cameras=args.show_cameras,
            camera_step=args.camera_step,
            camera_arrow_length=args.camera_arrow_length,
        )
        print(f"[{index}/{len(pose_paths)}] {dataset}/{scene}/{method} -> {output}", flush=True)


if __name__ == "__main__":
    main()
