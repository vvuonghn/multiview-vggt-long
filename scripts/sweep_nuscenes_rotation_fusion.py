#!/usr/bin/env python3
"""Evaluate a compact 25-point NuScenes rotation-fusion sweep in memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_waymo import load_gt_poses
from scripts.eval_vis_pcd_traj import align_pred_cam2world_to_gt
from scripts.fuse_backbone_rotations import (
    fuse_increments,
    integrate,
    load_poses,
    relative_rotations,
)


def resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def scene_metrics(config: dict, scene: str, weight: float, sigma: float) -> dict:
    cameras = list(config["camera_order"])
    camera_index = cameras.index(config["reference_camera"])
    source_root = resolve(config["source_root"])
    reference_dir = source_root / config["reference_model"] / scene
    reference = load_poses(reference_dir / "camera_poses_all_views.txt", len(cameras))
    reference_rotations = reference[:, camera_index, :3, :3]
    reference_increments = relative_rotations(reference_rotations)

    auxiliary_increments = []
    for model in config["auxiliary_models"]:
        poses = load_poses(
            source_root / model / scene / "camera_poses_all_views.txt", len(cameras)
        )
        if poses.shape != reference.shape:
            raise ValueError(f"{model}/{scene}: pose shape {poses.shape} != {reference.shape}")
        auxiliary_increments.append(relative_rotations(poses[:, camera_index, :3, :3]))

    fused_increments, correction = fuse_increments(
        reference_increments,
        auxiliary_increments,
        [weight] * len(auxiliary_increments),
        sigma,
    )
    fused_rotations = integrate(reference_rotations[0], fused_increments)
    predicted = reference[:, camera_index].copy()
    predicted[:, :3, :3] = fused_rotations
    ground_truth = load_gt_poses(resolve(config["data_root"]) / scene, config["reference_camera"])
    _, _, _, _, trajectory = align_pred_cam2world_to_gt(
        ground_truth,
        predicted,
        visualize=False,
        save_plot_path=None,
        save_ply_path=None,
        save_3d_plot_path=None,
    )

    # Camera centers are unchanged by this rotation-only method, so trajectory
    # Sim(3) alignment and the aligned reference point cloud are unchanged.
    with (reference_dir / "eval_metrics.json").open(encoding="utf-8") as handle:
        baseline = json.load(handle)
    metrics = {
        "trajectory": trajectory,
        "pcd_after_icp": baseline["pcd_after_icp"],
        "diagnostics": {
            "mean_rotation_correction_deg": float(np.degrees(correction).mean()),
            "max_rotation_correction_deg": float(np.degrees(correction).max()),
            "geometry_metrics_inherited_from": str(reference_dir / "eval_metrics.json"),
        },
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs/tuning/nuscenes-backbone-rotation-fusion-sweep.yaml",
    )
    parser.add_argument("--scenes", nargs="*")
    args = parser.parse_args()
    config = load_config(args.config)
    data_root = resolve(config["data_root"])
    output_root = resolve(config["output_root"])
    scenes = args.scenes or sorted(path.name for path in data_root.glob("scene-*") if path.is_dir())
    if not scenes:
        raise ValueError(f"no NuScenes scenes found under {data_root}")

    results = []
    for sigma in config["sigmas"]:
        for weight in config["weights"]:
            tag = f"sigma-{float(sigma):g}_weight-{float(weight):g}"
            candidate_root = output_root / tag
            candidate_root.mkdir(parents=True, exist_ok=True)
            candidate_config = dict(config)
            candidate_config.update({"selected_sigma": float(sigma), "selected_weight": float(weight)})
            with (candidate_root / "config.yaml").open("w", encoding="utf-8") as handle:
                yaml.safe_dump(candidate_config, handle, sort_keys=False)

            rows = []
            for scene in scenes:
                metrics = scene_metrics(config, scene, float(weight), float(sigma))
                scene_dir = candidate_root / scene
                scene_dir.mkdir(parents=True, exist_ok=True)
                with (scene_dir / "eval_metrics.json").open("w", encoding="utf-8") as handle:
                    json.dump(metrics, handle, indent=2)
                rows.append(metrics)

            mean = {
                key: float(np.mean([row["trajectory"][key] for row in rows]))
                for key in ("ATE_RMSE", "RTE_RMSE", "RRE_RMSE")
            }
            mean["chamfer"] = float(
                np.mean([row["pcd_after_icp"]["chamfer"] for row in rows])
            )
            results.append((mean["RRE_RMSE"], mean["chamfer"], mean["ATE_RMSE"], tag, mean))
            print(tag, json.dumps(mean, sort_keys=True), flush=True)

    print("\nTop candidates:")
    for _, _, _, tag, mean in sorted(results)[:10]:
        print(tag, json.dumps(mean, sort_keys=True))


if __name__ == "__main__":
    main()
