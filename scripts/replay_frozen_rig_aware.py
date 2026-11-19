#!/usr/bin/env python3
"""Replay rig-aware optimization from frozen raw chunk predictions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loop_utils.config_utils import load_config
from loop_utils.sim3utils import merge_ply_files, save_confident_pointcloud_batch
from rig_aware.optimizer import optimize_rig_aware_from_runner
from rig_aware.refusion import transform_frame_points
from utils.chunking import shared_local_indices
from rig_aware.visual_rotation import extract_visual_translation_directions


def load_manifest(path: Path, camera_order: list[str]):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    chunk_times: dict[int, list[int]] = {}
    for row in rows:
        chunk = int(row["chunk_idx"])
        time = int(row["time_idx"])
        if time not in chunk_times.setdefault(chunk, []):
            chunk_times[chunk].append(time)
    times = sorted({time for values in chunk_times.values() for time in values})
    time_to_offset = {time: idx for idx, time in enumerate(times)}
    frame_indices = [
        [time_to_offset[time] * len(camera_order) + camera for time in values for camera in range(len(camera_order))]
        for _, values in sorted(chunk_times.items())
    ]
    metadata = [{"time_idx": time, "camera": camera} for time in times for camera in camera_order]
    return times, [values for _, values in sorted(chunk_times.items())], frame_indices, metadata


def project_so3(matrices: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.mean(matrices, axis=0))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def recover_absolute_sim3(
    source: Path,
    chunk_times: list[list[int]],
    time_values: list[int],
    camera_count: int,
):
    poses = np.loadtxt(source / "_alignment_variants/sim3/camera_poses_all_views.txt").reshape(-1, 4, 4)
    time_to_offset = {time: idx for idx, time in enumerate(time_values)}
    absolute = []
    for chunk, times in enumerate(chunk_times):
        later_times = set().union(*(map(set, chunk_times[chunk + 1 :]))) if chunk + 1 < len(chunk_times) else set()
        owned_times = [time for time in times if time not in later_times] or list(times)
        raw = np.load(source / "_tmp_results_unaligned" / f"chunk_{chunk}.npy", allow_pickle=True).item()
        local_poses = np.asarray(raw["extrinsic"])
        local, global_poses = [], []
        local_time = {time: idx for idx, time in enumerate(times)}
        for time in owned_times:
            for camera in range(camera_count):
                local.append(local_poses[local_time[time] * camera_count + camera])
                global_poses.append(poses[time_to_offset[time] * camera_count + camera])
        local = np.asarray(local)
        global_poses = np.asarray(global_poses)
        rotation = project_so3(
            global_poses[:, :3, :3] @ np.transpose(local[:, :3, :3], (0, 2, 1))
        )
        rotated_center = np.einsum("ij,nj->ni", rotation, local[:, :3, 3])
        target_center = global_poses[:, :3, 3]
        source_zero = rotated_center - rotated_center.mean(axis=0)
        target_zero = target_center - target_center.mean(axis=0)
        scale = float(np.sum(source_zero * target_zero) / np.sum(source_zero * source_zero))
        translation = target_center.mean(axis=0) - scale * (rotation @ local[:, :3, 3].mean(axis=0))
        absolute.append((scale, rotation, translation))
    return absolute


def absolute_to_sequential(absolute):
    sequential = []
    for (scale_a, rotation_a, translation_a), (scale_b, rotation_b, translation_b) in zip(
        absolute[:-1], absolute[1:]
    ):
        sequential.append(
            (
                scale_b / scale_a,
                rotation_a.T @ rotation_b,
                (rotation_a.T @ (translation_b - translation_a)) / scale_a,
            )
        )
    return sequential


def materialize_outputs(
    output: Path,
    export,
    time_values,
    metadata,
    camera_order: list[str],
):
    time_to_idx = {int(value): idx for idx, value in enumerate(time_values)}
    poses, intrinsics = [], []
    for meta in metadata:
        time = time_to_idx[int(meta["time_idx"])]
        camera = camera_order.index(meta["camera"])
        body_rotation = export["body_rotation"][time]
        body_center = export["body_center"][time]
        pose = np.eye(4)
        pose[:3, :3] = body_rotation @ export["extrinsic_rotation"][camera]
        pose[:3, 3] = body_center + body_rotation @ export["extrinsic_translation"][camera]
        poses.append(pose)
        log_fx, log_fy, cx, cy = export["intrinsics"][camera]
        intrinsics.append([np.exp(log_fx), np.exp(log_fy), cx, cy])
    poses = np.asarray(poses)
    intrinsics = np.asarray(intrinsics)
    camera_count = len(camera_order)
    np.savetxt(output / "camera_poses_all_views.txt", poses.reshape(-1, 16))
    np.savetxt(output / "camera_poses.txt", poses[::camera_count].reshape(-1, 16))
    np.savetxt(output / "intrinsic_all_views.txt", intrinsics)
    np.savetxt(output / "intrinsic.txt", intrinsics[::camera_count])
    return poses


def refine_centers_with_visual_directions(result, image_root: Path, intrinsic_root: Path,
                                          camera_order: list[str], rig: np.ndarray,
                                          deltas: list[int]):
    """Use scale-free essential translation directions to refine body centers."""
    centers = np.asarray(result["export"]["body_center"], dtype=np.float64)
    rotations = np.asarray(result["export"]["body_rotation"], dtype=np.float64)
    a, b, directions, weights = extract_visual_translation_directions(
        image_root, intrinsic_root, camera_order, rig, deltas
    )
    if len(a) < 3:
        return centers, {"translation_edges": int(len(a)), "translation_refined": False}
    weights = weights / max(float(np.median(weights)), 1e-8)
    # Normalize the prior by the current trajectory step, making the update
    # scale-free and independent of a hand-tuned metric translation threshold.
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    step_scale = max(float(np.median(steps[steps > 1e-6])) if np.any(steps > 1e-6) else 1.0, 1e-3)
    initial = centers.copy()

    def residual(flat):
        current = flat.reshape(-1, 3)
        values = []
        for idx, (ia, ib) in enumerate(zip(a, b)):
            observed = rotations[ia].T @ (current[ib] - current[ia])
            norm = np.linalg.norm(observed)
            if norm < 1e-8:
                continue
            predicted = observed / norm
            # Cross-product residual is invariant to unknown metric scale.
            values.extend((np.sqrt(weights[idx]) * np.cross(predicted, directions[idx])).tolist())
        values.extend((0.20 / step_scale * (current - initial)).ravel().tolist())
        return np.asarray(values, dtype=np.float64)

    solved = least_squares(residual, initial.ravel(), method="trf", max_nfev=80)
    refined = solved.x.reshape(-1, 3)
    return refined, {
        "translation_edges": int(len(a)),
        "translation_refined": bool(solved.success),
        "translation_cost_before": float(np.mean(residual(initial.ravel()) ** 2)),
        "translation_cost_after": float(np.mean(residual(solved.x) ** 2)),
    }


def refusion(
    source: Path, output: Path, export, poses, frame_indices, config, camera_order
):
    point_config = config["Model"]["Pointcloud_Save"]
    pcd_dir = output / "pcd"
    pcd_dir.mkdir(exist_ok=True)
    center_mode = config.get("Model", {}).get("rig_aware", {}).get(
        "refusion_center_mode", "body_pose"
    )
    if center_mode not in ("body_pose", "chunk_observation"):
        raise ValueError(f"unsupported rig_aware.refusion_center_mode: {center_mode}")
    model_config = config.get("Model", {})
    pose_mode = model_config.get("rig_aware", {}).get(
        "refusion_pose_mode",
        model_config.get("Pointcloud_Save", {}).get(
            "refusion_pose_mode", "camera_pose"
        ),
    )
    if pose_mode not in ("camera_pose", "chunk_sim3"):
        raise ValueError(f"unsupported rig_aware.refusion_pose_mode: {pose_mode}")
    diagnostics = {
        "chunks": [],
        "method": "cycle-gated visual factors + scaled pose re-fusion",
        "center_mode": center_mode,
        "pose_mode": pose_mode,
    }
    for chunk, global_indices in enumerate(frame_indices):
        data = np.load(source / "_tmp_results_unaligned" / f"chunk_{chunk}.npy", allow_pickle=True).item()
        points = np.asarray(data["world_points"]).copy()
        old_poses = np.asarray(data["extrinsic"])
        scale = float(export["chunk_scale"][chunk])
        # Far monocular points dominate predicted-to-GT accuracy error.  A
        # camera-relative range gate is estimator-only (no lidar/GT access)
        # and remains invariant to the chunk coordinate frame.  Apply the
        # optimized chunk scale so the threshold is in fused-world units.
        max_point_distance = point_config.get("max_point_distance")
        if max_point_distance is not None:
            camera_centers = old_poses[:, None, None, :3, 3]
            point_distance = scale * np.linalg.norm(
                points - camera_centers, axis=-1
            )
        else:
            point_distance = None
        chunk_rotation = export["chunk_rotation"][chunk]
        chunk_translation = export["chunk_translation"][chunk]
        if pose_mode == "chunk_sim3":
            # Dense point maps already share the chunk coordinate system used
            # by the raw-overlap objective.  Apply its optimized Sim(3)
            # directly; per-frame body/rig warping would deform this internally
            # consistent submap after it has been aligned.
            points = (
                scale * np.einsum("ij,...j->...i", chunk_rotation, points)
                + chunk_translation
            )
        else:
            for local, global_index in enumerate(global_indices):
                new_pose = poses[global_index].copy()
                if center_mode == "chunk_observation":
                    new_pose[:3, 3] = (
                        scale * (chunk_rotation @ old_poses[local, :3, 3])
                        + chunk_translation
                    )
                points[local] = transform_frame_points(
                    points[local], old_poses[local], new_pose, scale
                )
        confidence = np.asarray(data["world_points_conf"]).copy()
        pointcloud_cameras = point_config.get("cameras")
        if pointcloud_cameras:
            selected_cameras = {
                camera_order.index(name)
                for name in pointcloud_cameras
                if name in camera_order
            }
            for local_index in range(confidence.shape[0]):
                if local_index % len(camera_order) not in selected_cameras:
                    confidence[local_index] = 0.0
        if point_distance is not None:
            confidence[point_distance > float(max_point_distance)] = 0.0
        min_image_row_fraction = float(
            point_config.get("min_image_row_fraction", 0.0)
        )
        if min_image_row_fraction > 0.0:
            image_height = confidence.shape[-2]
            first_row = int(round(min_image_row_fraction * image_height))
            confidence[..., :first_row, :] = 0.0
        valid = confidence[np.isfinite(confidence) & (confidence > 0)]
        percentile = float(point_config["conf_threshold_coef"])
        percentile = percentile * 100.0 if percentile <= 1.0 else percentile
        threshold = float(np.percentile(valid, percentile)) if len(valid) else -1.0
        colors = (np.asarray(data["images"]).transpose(0, 2, 3, 1) * 255).astype(np.uint8)
        np.random.seed(42 + chunk)
        save_confident_pointcloud_batch(
            points, colors, confidence, str(pcd_dir / f"{chunk}_pcd.ply"), threshold,
            sample_ratio=float(point_config["sample_ratio"]),
        )
        diagnostics["chunks"].append({
            "chunk": chunk,
            "scale": scale,
            "confidence_threshold": threshold,
            "max_point_distance": max_point_distance,
            "min_image_row_fraction": min_image_row_fraction,
            "pose_mode": pose_mode,
            "pointcloud_cameras": pointcloud_cameras,
        })
    merge_ply_files(str(pcd_dir), str(pcd_dir / "combined_pcd.ply"))
    (output / "refusion.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--camera-order", required=True)
    parser.add_argument("--traj-camera", required=True)
    parser.add_argument(
        "--materialize-checkpoint",
        choices=("chunk_wise", "full_opt", "both"),
        default="both",
    )
    parser.add_argument(
        "--load-checkpoints",
        action="store_true",
        help="Reuse compact checkpoint NPZ files already written to --output.",
    )
    args = parser.parse_args()
    camera_order = [value.strip() for value in args.camera_order.split(",") if value.strip()]
    args.output.mkdir(parents=True, exist_ok=True)
    time_values, chunk_times, frame_indices, metadata = load_manifest(
        args.source / "multiview_frame_manifest.csv", camera_order
    )
    config = load_config(str(args.config))
    if args.load_checkpoints:
        checkpoint_exports = {
            checkpoint: dict(
                np.load(
                    args.output / f"checkpoint_{checkpoint}.npz",
                    allow_pickle=False,
                )
            )
            for checkpoint in ("chunk_wise", "full_opt")
        }
    else:
        absolute = recover_absolute_sim3(
            args.source, chunk_times, time_values, len(camera_order)
        )
        runner = SimpleNamespace(
            config=config,
            is_multiview=True,
            active_camera_order=camera_order,
            traj_camera=args.traj_camera,
            img_meta=metadata,
            chunk_indices=[
                (min(values), max(values) + 1) for values in frame_indices
            ],
            chunk_frame_indices=frame_indices,
            result_unaligned_dir=str(args.source / "_tmp_results_unaligned"),
            output_dir=str(args.output),
            img_dir=str(args.data / "image"),
            loop_sim3_list=[],
        )
        runner._resolve_active_camera = (
            lambda name: name if name in camera_order else None
        )
        runner._chunk_image_indices = lambda chunk: frame_indices[chunk]

        def overlap(chunk):
            local_a, local_b = shared_local_indices(
                frame_indices[chunk], frame_indices[chunk + 1]
            )
            alignment_count = int(
                config["Model"].get("chunk_alignment_timesteps", 6)
            ) * len(camera_order)
            return local_a[-alignment_count:], local_b[-alignment_count:]

        runner._overlap_local_indices = overlap
        result = optimize_rig_aware_from_runner(
            runner, absolute_to_sequential(absolute)
        )
        checkpoint_exports = result.get(
            "checkpoint_exports",
            {"chunk_wise": result["export"], "full_opt": result["export"]},
        )
        for checkpoint, export in checkpoint_exports.items():
            np.savez(
                args.output / f"checkpoint_{checkpoint}.npz",
                **export,
            )

    checkpoints = (
        ("chunk_wise", "full_opt")
        if args.materialize_checkpoint == "both"
        else (args.materialize_checkpoint,)
    )
    for checkpoint in checkpoints:
        checkpoint_dir = args.output / checkpoint
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        export = checkpoint_exports[checkpoint]
        poses = materialize_outputs(
            checkpoint_dir,
            export,
            time_values,
            metadata,
            camera_order,
        )
        refusion(
            args.source,
            checkpoint_dir,
            export,
            poses,
            frame_indices,
            config,
            camera_order,
        )


if __name__ == "__main__":
    main()
