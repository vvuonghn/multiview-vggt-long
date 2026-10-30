#!/usr/bin/env python3
"""Re-fuse raw VGGT point maps using refined per-frame camera poses."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loop_utils.sim3utils import merge_ply_files, save_confident_pointcloud_batch
from rig_aware.refusion import transform_frame_points


def load_config(path: Path) -> dict:
    with path.open() as handle:
        config = yaml.safe_load(handle) or {}
    inherited = config.get("inherit_from")
    if inherited:
        inherited_path = Path(inherited)
        if not inherited_path.is_absolute():
            inherited_path = Path(__file__).resolve().parents[1] / inherited_path
        base = load_config(inherited_path)
        update_recursive(base, config)
        return base
    return config


def update_recursive(base: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            update_recursive(base[key], value)
        else:
            base[key] = value


def load_poses(path: Path) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values[None]
    return values.reshape(-1, 4, 4)


def load_chunk_times(manifest: Path) -> dict[int, list[int]]:
    output: dict[int, list[int]] = {}
    with manifest.open(newline="") as handle:
        for row in csv.DictReader(handle):
            chunk = int(row["chunk_idx"])
            time = int(row["time_idx"])
            if time not in output.setdefault(chunk, []):
                output[chunk].append(time)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path, help="original reconstruction directory")
    parser.add_argument("--refined", required=True, type=Path, help="directory containing refined all-view poses")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--camera-order", required=True)
    parser.add_argument(
        "--geometry-mode",
        choices=("body_pose", "body_rotation_chunk_center", "chunk_sim3"),
        default="body_pose",
        help=(
            "body_pose reprojects every point map through the optimized camera pose; "
            "body_rotation_chunk_center keeps optimized rotations but preserves each "
            "Sim(3)-mapped local camera center; "
            "chunk_sim3 applies only the optimized chunk similarity transform"
        ),
    )
    args = parser.parse_args()

    cameras = [value.strip() for value in args.camera_order.split(",") if value.strip()]
    refined_poses = load_poses(args.refined / "camera_poses_all_views.txt")
    chunk_times = load_chunk_times(args.source / "multiview_frame_manifest.csv")
    config = load_config(args.config)
    point_cfg = config["Model"]["Pointcloud_Save"]
    use_filter = point_cfg.get("use_conf_filter", point_cfg.get("use_confidence_filtering", True))
    sample_ratio = float(point_cfg["sample_ratio"])

    alignment_paths = (
        args.refined / "rig_aware" / "optimized_alignment.npz",
        args.source / "rig_aware" / "optimized_alignment.npz",
    )
    alignment_path = next((path for path in alignment_paths if path.is_file()), None)
    if alignment_path is None:
        raise FileNotFoundError(
            "pose-consistent re-fusion requires rig_aware/optimized_alignment.npz "
            "to recover each chunk's similarity scale"
        )
    with np.load(alignment_path) as alignment:
        chunk_scales = np.asarray(alignment["chunk_scale"], dtype=np.float64)
        chunk_rotations = np.asarray(alignment["chunk_rotation"], dtype=np.float64)
        chunk_translations = np.asarray(alignment["chunk_translation"], dtype=np.float64)

    pcd_dir = args.output / "pcd"
    pcd_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = {"chunks": [], "camera_order": cameras, "sample_ratio": sample_ratio}

    for chunk, times in sorted(chunk_times.items()):
        raw_path = args.source / "_tmp_results_unaligned" / f"chunk_{chunk}.npy"
        if not raw_path.exists():
            raise FileNotFoundError(
                f"missing {raw_path}; rerun reconstruction with Model.delete_temp_files=false"
            )
        data = np.load(raw_path, allow_pickle=True).item()
        points = np.asarray(data["world_points"]).copy()
        old_poses = np.asarray(data["extrinsic"])
        expected = len(times) * len(cameras)
        if len(points) != expected or len(old_poses) != expected:
            raise ValueError(
                f"chunk {chunk}: expected {expected} frames from manifest, "
                f"got points={len(points)}, poses={len(old_poses)}"
            )

        if args.geometry_mode == "chunk_sim3":
            points = (
                float(chunk_scales[chunk])
                * np.einsum("ij,nhwj->nhwi", chunk_rotations[chunk], points)
                + chunk_translations[chunk][None, None, None, :]
            )
        else:
            for local_time, global_time in enumerate(times):
                for camera in range(len(cameras)):
                    local = local_time * len(cameras) + camera
                    global_index = global_time * len(cameras) + camera
                    new_pose = refined_poses[global_index].copy()
                    if args.geometry_mode == "body_rotation_chunk_center":
                        new_pose[:3, 3] = (
                            float(chunk_scales[chunk])
                            * (chunk_rotations[chunk] @ old_poses[local, :3, 3])
                            + chunk_translations[chunk]
                        )
                    points[local] = transform_frame_points(
                        points[local],
                        old_poses[local],
                        new_pose,
                        scale=float(chunk_scales[chunk]),
                    )

        conf = np.asarray(data["world_points_conf"])
        valid_conf = conf[np.isfinite(conf) & (conf > 0)]
        if use_filter and valid_conf.size:
            percentile = float(point_cfg["conf_threshold_coef"])
            if percentile <= 1.0:
                percentile *= 100.0
            threshold = float(np.percentile(valid_conf, percentile))
        else:
            threshold = -1.0
        images = np.asarray(data["images"])
        colors = (images.transpose(0, 2, 3, 1) * 255).astype(np.uint8)
        np.random.seed(42 + chunk)
        save_confident_pointcloud_batch(
            points, colors, conf, str(pcd_dir / f"{chunk}_pcd.ply"),
            threshold, sample_ratio=sample_ratio,
        )
        diagnostics["chunks"].append(
            {
                "chunk": chunk,
                "frames": len(points),
                "scale": float(chunk_scales[chunk]),
                "confidence_threshold": threshold,
                "geometry_mode": args.geometry_mode,
            }
        )

    merge_ply_files(str(pcd_dir), str(pcd_dir / "combined_pcd.ply"))
    with (args.output / "refusion.json").open("w") as handle:
        json.dump(diagnostics, handle, indent=2)


if __name__ == "__main__":
    main()
