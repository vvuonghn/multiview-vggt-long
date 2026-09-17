#!/usr/bin/env python3
"""Fuse auxiliary backbone rotations into a reference trajectory without GT."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_poses(path: Path, camera_count: int) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values[None]
    poses = values.reshape(-1, 4, 4)
    if len(poses) % camera_count:
        raise ValueError(f"{path}: {len(poses)} poses is not divisible by {camera_count}")
    return poses.reshape(-1, camera_count, 4, 4)


def relative_rotations(rotations: np.ndarray) -> np.ndarray:
    return np.transpose(rotations[:-1], (0, 2, 1)) @ rotations[1:]


def integrate(initial: np.ndarray, increments: np.ndarray) -> np.ndarray:
    output = [initial]
    for increment in increments:
        output.append(output[-1] @ increment)
    return np.stack(output)


def fuse_increments(reference: np.ndarray, auxiliaries: list[np.ndarray], weights: list[float], sigma: float):
    corrections = []
    effective_weights = []
    for auxiliary, base_weight in zip(auxiliaries, weights):
        correction = Rotation.from_matrix(np.transpose(reference, (0, 2, 1)) @ auxiliary).as_rotvec()
        magnitude = np.linalg.norm(correction, axis=-1)
        robust_weight = float(base_weight) / (1.0 + (magnitude / max(float(sigma), 1e-8)) ** 2)
        corrections.append(correction)
        effective_weights.append(robust_weight)
    correction = np.sum(
        np.stack([value * weight[:, None] for value, weight in zip(corrections, effective_weights)]),
        axis=0,
    )
    denominator = 1.0 + np.sum(np.stack(effective_weights), axis=0)
    correction /= denominator[:, None]
    return reference @ Rotation.from_rotvec(correction).as_matrix(), np.linalg.norm(correction, axis=-1)


def copy_or_link_reference_artifacts(reference: Path, output: Path) -> None:
    for name in ("intrinsic.txt", "intrinsic_all_views.txt", "multiview_frame_manifest.csv"):
        source = reference / name
        if source.exists():
            shutil.copy2(source, output / name)
    pointcloud = reference / "pcd"
    if pointcloud.exists() and not (output / "pcd").exists():
        (output / "pcd").symlink_to(os.path.relpath(pointcloud, output), target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--auxiliary", required=True, type=Path, action="append")
    parser.add_argument("--weight", required=True, type=float, action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera-order", required=True)
    parser.add_argument("--reference-camera", required=True)
    parser.add_argument("--sigma", type=float, default=0.03)
    args = parser.parse_args()

    if len(args.auxiliary) != len(args.weight):
        raise ValueError("provide exactly one --weight for every --auxiliary")
    if any(weight < 0 for weight in args.weight):
        raise ValueError("fusion weights must be non-negative")
    cameras = [value.strip() for value in args.camera_order.split(",") if value.strip()]
    reference_camera = cameras.index(args.reference_camera)
    reference = load_poses(args.reference / "camera_poses_all_views.txt", len(cameras))
    auxiliary = [
        load_poses(path / "camera_poses_all_views.txt", len(cameras)) for path in args.auxiliary
    ]
    if any(poses.shape != reference.shape for poses in auxiliary):
        raise ValueError("reference and auxiliary trajectories must have identical shapes")

    reference_rotations = reference[:, reference_camera, :3, :3]
    reference_increments = relative_rotations(reference_rotations)
    auxiliary_increments = [
        relative_rotations(poses[:, reference_camera, :3, :3]) for poses in auxiliary
    ]
    fused_increments, correction = fuse_increments(
        reference_increments, auxiliary_increments, args.weight, args.sigma
    )
    fused_rotations = integrate(reference_rotations[0], fused_increments)

    output_poses = reference.copy()
    for time in range(len(reference)):
        global_correction = fused_rotations[time] @ reference_rotations[time].T
        output_poses[time, :, :3, :3] = global_correction[None] @ reference[time, :, :3, :3]

    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output / "camera_poses_all_views.txt", output_poses.reshape(-1, 16))
    np.savetxt(
        args.output / "camera_poses.txt",
        output_poses[:, reference_camera].reshape(-1, 16),
    )
    copy_or_link_reference_artifacts(args.reference, args.output)
    diagnostics = {
        "reference": str(args.reference),
        "auxiliary": [str(path) for path in args.auxiliary],
        "weights": args.weight,
        "sigma": args.sigma,
        "mean_correction_deg": float(np.degrees(correction).mean()),
        "max_correction_deg": float(np.degrees(correction).max()),
        "uses_ground_truth": False,
    }
    with (args.output / "backbone_rotation_fusion.json").open("w") as handle:
        json.dump(diagnostics, handle, indent=2)


if __name__ == "__main__":
    main()
