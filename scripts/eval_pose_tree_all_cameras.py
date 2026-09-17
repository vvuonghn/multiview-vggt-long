#!/usr/bin/env python3
"""Evaluate every multi-camera pose file below tools/campose/Pose."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_waymo import load_gt_poses, load_pose_matrices
from scripts.eval_vis_pcd_traj import align_pred_cam2world_to_gt


CAMERAS = {
    "waymo": ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"),
    "nuscenes": (
        "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_BACK_LEFT", "CAM_BACK",
        "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT",
    ),
}
GT_ROOTS = {
    "waymo": REPO_ROOT / "data" / "waymo",
    "nuscenes": Path("/home/dal812658/work/data/nuscenes"),
}
METRIC_NAMES = ("ATE_RMSE", "RTE_RMSE", "RRE_RMSE")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pose-root", type=Path,
        default=REPO_ROOT / "tools" / "campose" / "Pose",
    )
    parser.add_argument("--dataset", choices=("waymo", "nuscenes", "all"), default="all")
    parser.add_argument("--metrics-name", default="eval.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resample_poses(poses: np.ndarray, output_count: int) -> np.ndarray:
    """Synchronize poses over normalized time using linear translation and rotation SLERP."""
    if len(poses) == output_count:
        return poses.copy()
    source_time = np.linspace(0.0, 1.0, len(poses))
    output_time = np.linspace(0.0, 1.0, output_count)
    output = np.tile(np.eye(4, dtype=np.float64), (output_count, 1, 1))
    output[:, :3, :3] = Slerp(
        source_time, Rotation.from_matrix(poses[:, :3, :3])
    )(output_time).as_matrix()
    output[:, :3, 3] = np.column_stack([
        np.interp(output_time, source_time, poses[:, axis, 3]) for axis in range(3)
    ])
    return output


def evaluate_one(pose_path: Path, dataset: str, scene: str) -> dict:
    cameras = CAMERAS[dataset]
    raw = load_pose_matrices(pose_path)
    if len(raw) % len(cameras):
        raise ValueError(f"{len(raw)} poses are not divisible by {len(cameras)} cameras")
    prediction = raw.reshape(-1, len(cameras), 4, 4)

    by_camera = {}
    original_gt_count = None
    rpe_delta = None
    for camera_index, camera in enumerate(cameras):
        ground_truth = load_gt_poses(GT_ROOTS[dataset] / scene, camera)
        predicted = prediction[:, camera_index]
        original_gt_count = len(ground_truth)
        rpe_delta = max(
            1,
            round((len(predicted) - 1) / max(original_gt_count - 1, 1)),
        )
        ground_truth = resample_poses(ground_truth, len(predicted))
        _, _, _, _, camera_metrics = align_pred_cam2world_to_gt(
            ground_truth,
            predicted,
            visualize=False,
            save_plot_path=None,
            save_ply_path=None,
            save_3d_plot_path=None,
            rpe_delta=rpe_delta,
        )
        by_camera[camera] = camera_metrics

    primary_camera = cameras[0]
    return {
        "trajectory": by_camera[primary_camera],
        "trajectory_by_camera": by_camera,
        "trajectory_mean": {
            metric: float(np.mean([values[metric] for values in by_camera.values()]))
            for metric in METRIC_NAMES
        },
        "trajectory_evaluation": {
            "prediction_frame_count": len(prediction),
            "ground_truth_frame_count": original_gt_count,
            "gt_resampled": original_gt_count != len(prediction),
            "rpe_delta": rpe_delta,
            "alignment": "independent Sim3 and global heading alignment per camera",
        },
    }


def main() -> None:
    args = parse_args()
    pose_root = args.pose_root.resolve()
    datasets = ("waymo", "nuscenes") if args.dataset == "all" else (args.dataset,)
    pose_paths = [
        path
        for dataset in datasets
        for path in sorted((pose_root / dataset).glob("*/*/camera_poses_all_views.txt"))
    ]
    if not pose_paths:
        raise FileNotFoundError(f"No pose files below {pose_root}")

    completed = skipped = 0
    failures = []
    for index, pose_path in enumerate(pose_paths, 1):
        dataset, scene, method = pose_path.parts[-4:-1]
        output = pose_path.parent / args.metrics_name
        if output.exists() and not args.overwrite:
            skipped += 1
            print(f"[{index}/{len(pose_paths)}] SKIP {dataset}/{scene}/{method}", flush=True)
            continue
        try:
            metrics = evaluate_one(pose_path, dataset, scene)
            with output.open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2)
                handle.write("\n")
            completed += 1
            print(f"[{index}/{len(pose_paths)}] OK {dataset}/{scene}/{method}", flush=True)
        except Exception as error:  # Continue so one malformed method does not hide other results.
            failures.append({"path": str(pose_path), "error": f"{type(error).__name__}: {error}"})
            print(f"[{index}/{len(pose_paths)}] FAILED {dataset}/{scene}/{method}: {error}", flush=True)

    if failures:
        failure_path = pose_root / "eval_failures.json"
        with failure_path.open("w", encoding="utf-8") as handle:
            json.dump(failures, handle, indent=2)
            handle.write("\n")
        print(f"Recorded {len(failures)} failure(s) in {failure_path}")
    print(f"Completed: {completed}; skipped: {skipped}; failed: {len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
