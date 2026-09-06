#!/usr/bin/env python3
"""Refine a synchronized camera-rig trajectory without using evaluation GT."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out


def robust_rotation_mean(rotations: np.ndarray, iterations: int = 8, sigma: float = 0.02):
    """Cauchy IRLS mean on SO(3), returning mean and angular agreement."""
    mean = project_so3(np.mean(rotations, axis=0))
    weights = np.ones(len(rotations), dtype=np.float64)
    residual = np.zeros(len(rotations), dtype=np.float64)
    for _ in range(iterations):
        residual_vectors = Rotation.from_matrix(mean.T[None] @ rotations).as_rotvec()
        residual = np.linalg.norm(residual_vectors, axis=1)
        weights = 1.0 / (1.0 + (residual / max(sigma, 1e-6)) ** 2)
        tangent = np.average(residual_vectors, axis=0, weights=weights)
        mean = mean @ Rotation.from_rotvec(tangent).as_matrix()
    agreement = float(np.sum(weights) / len(weights))
    return mean, agreement, residual


def load_poses(path: Path) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values[None]
    return values.reshape(-1, 4, 4)


def infer_rig_rotations(poses: np.ndarray) -> np.ndarray:
    time_count, camera_count = poses.shape[:2]
    rig = np.empty((camera_count, 3, 3), dtype=np.float64)
    rig[0] = np.eye(3)
    for camera in range(1, camera_count):
        candidates = np.stack(
            [poses[t, 0, :3, :3].T @ poses[t, camera, :3, :3] for t in range(time_count)]
        )
        rig[camera], _, _ = robust_rotation_mean(candidates, sigma=0.035)
    return rig


def consensus_deltas(poses: np.ndarray, rig: np.ndarray):
    time_count, camera_count = poses.shape[:2]
    deltas, agreements, spreads = [], [], []
    for time in range(time_count - 1):
        candidates = []
        for camera in range(camera_count):
            r0 = poses[time, camera, :3, :3]
            r1 = poses[time + 1, camera, :3, :3]
            camera_delta = r0.T @ r1
            candidates.append(rig[camera] @ camera_delta @ rig[camera].T)
        mean, agreement, residual = robust_rotation_mean(np.stack(candidates), sigma=0.012)
        deltas.append(mean)
        agreements.append(agreement)
        spreads.append(float(np.median(residual)))
    return np.stack(deltas), np.asarray(agreements), np.asarray(spreads)


def adaptive_deltas(raw: np.ndarray, consensus: np.ndarray, agreement: np.ndarray, strength: float):
    output = []
    for idx, (raw_delta, consensus_delta) in enumerate(zip(raw, consensus)):
        correction = Rotation.from_matrix(raw_delta.T @ consensus_delta).as_rotvec()
        # Trust consensus only when multiple cameras agree. Keep a conservative
        # floor so a single noisy FRONT estimate can still be corrected.
        alpha = np.clip(strength * (0.25 + 0.75 * agreement[idx]), 0.0, 1.0)
        output.append(raw_delta @ Rotation.from_rotvec(alpha * correction).as_matrix())
    return np.stack(output)


def smooth_delta_acceleration(deltas: np.ndarray, agreement: np.ndarray, strength: float):
    rotvec = Rotation.from_matrix(deltas).as_rotvec()
    out = rotvec.copy()
    for idx in range(1, len(rotvec) - 1):
        predicted = 0.5 * (rotvec[idx - 1] + rotvec[idx + 1])
        residual = predicted - rotvec[idx]
        # Preserve genuine turns; suppress only small high-frequency residuals,
        # and do more work where camera consensus is weak.
        scale = np.linalg.norm(residual)
        robust = 1.0 / (1.0 + (scale / 0.025) ** 2)
        alpha = strength * (1.0 - agreement[idx]) * robust
        out[idx] += alpha * residual
    return Rotation.from_rotvec(out).as_matrix()


def visual_rotation_deltas(image_root: Path, intrinsic_root: Path, camera_order: list[str], rig: np.ndarray):
    """Estimate body-frame rotation increments from independent image matches."""
    import cv2

    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    image_lists = [sorted((image_root / camera).glob("*")) for camera in camera_order]
    time_count = min(map(len, image_lists))
    intrinsics = [np.loadtxt(intrinsic_root / f"{camera}.txt") for camera in camera_order]
    features = []
    for camera, paths in enumerate(image_lists):
        camera_features = []
        for path in paths[:time_count]:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                camera_features.append(([], None))
                continue
            camera_features.append(detector.detectAndCompute(gray, None))
        features.append(camera_features)

    output, support, spread = [], [], []
    for time in range(time_count - 1):
        candidates, weights = [], []
        for camera in range(len(camera_order)):
            kp0, des0 = features[camera][time]
            kp1, des1 = features[camera][time + 1]
            if des0 is None or des1 is None or len(des0) < 12 or len(des1) < 12:
                continue
            pairs = matcher.knnMatch(des0, des1, k=2)
            good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
            if len(good) < 12:
                continue
            p0 = np.float64([kp0[m.queryIdx].pt for m in good])
            p1 = np.float64([kp1[m.trainIdx].pt for m in good])
            essential, mask = cv2.findEssentialMat(
                p0, p1, intrinsics[camera], method=cv2.USAC_MAGSAC,
                prob=0.999, threshold=1.0,
            )
            if essential is None:
                continue
            if essential.shape[0] > 3:
                essential = essential[:3]
            inliers, rotation_10, _, _ = cv2.recoverPose(
                essential, p0, p1, intrinsics[camera], mask=mask
            )
            if inliers < 10:
                continue
            camera_delta = rotation_10.T
            candidates.append(rig[camera] @ camera_delta @ rig[camera].T)
            weights.append(float(inliers))
        if not candidates:
            output.append(np.eye(3))
            support.append(0.0)
            spread.append(np.inf)
            continue
        candidates = np.stack(candidates)
        mean, agreement, residual = robust_rotation_mean(candidates, sigma=0.02)
        output.append(mean)
        support.append(agreement * min(1.0, len(candidates) / 3.0))
        spread.append(float(np.median(residual)))
    return np.stack(output), np.asarray(support), np.asarray(spread)


def integrate(initial: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    rotations = [initial]
    for delta in deltas:
        rotations.append(rotations[-1] @ delta)
    return np.stack(rotations)


def write_variant(source: Path, output: Path, poses: np.ndarray, camera_order: list[str], diagnostics: dict):
    output.mkdir(parents=True, exist_ok=True)
    flat = poses.reshape(-1, 16)
    np.savetxt(output / "camera_poses_all_views.txt", flat)
    np.savetxt(output / "camera_poses.txt", poses[:, 0].reshape(-1, 16))
    intrinsic_all = source / "intrinsic_all_views.txt"
    intrinsic = source / "intrinsic.txt"
    if intrinsic_all.exists():
        shutil.copy2(intrinsic_all, output / intrinsic_all.name)
    if intrinsic.exists():
        shutil.copy2(intrinsic, output / intrinsic.name)
    pcd_target = source / "pcd"
    pcd_link = output / "pcd"
    if not pcd_link.exists():
        pcd_link.symlink_to(os.path.relpath(pcd_target, output), target_is_directory=True)
    diagnostics["camera_order"] = camera_order
    with (output / "rotation_refinement.json").open("w") as handle:
        json.dump(diagnostics, handle, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera-order", default="FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT")
    parser.add_argument("--mode", choices=("body-export", "consensus", "adaptive", "visual"), required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--intrinsic-root", type=Path)
    parser.add_argument("--consensus-strength", type=float, default=0.75)
    parser.add_argument("--smooth-strength", type=float, default=0.35)
    args = parser.parse_args()

    camera_order = [value.strip() for value in args.camera_order.split(",") if value.strip()]
    all_poses = load_poses(args.source / "camera_poses_all_views.txt")
    if len(all_poses) % len(camera_order):
        raise ValueError("pose count is not divisible by camera count")
    poses = all_poses.reshape(-1, len(camera_order), 4, 4)
    rig = infer_rig_rotations(poses)
    raw_delta = np.stack(
        [poses[t, 0, :3, :3].T @ poses[t + 1, 0, :3, :3] for t in range(len(poses) - 1)]
    )
    consensus, agreement, spread = consensus_deltas(poses, rig)

    if args.mode == "body-export":
        refined_delta = raw_delta
    elif args.mode == "consensus":
        refined_delta = consensus
    elif args.mode == "adaptive":
        refined_delta = adaptive_deltas(raw_delta, consensus, agreement, args.consensus_strength)
        refined_delta = smooth_delta_acceleration(refined_delta, agreement, args.smooth_strength)
    else:
        if args.image_root is None or args.intrinsic_root is None:
            raise ValueError("visual mode requires --image-root and --intrinsic-root")
        visual, visual_support, visual_spread = visual_rotation_deltas(
            args.image_root, args.intrinsic_root, camera_order, rig
        )
        refined_delta = adaptive_deltas(raw_delta, visual, visual_support, args.consensus_strength)
        agreement = visual_support
        spread = visual_spread

    body_rotation = integrate(poses[0, 0, :3, :3], refined_delta)
    refined = poses.copy()
    for time in range(len(refined)):
        for camera in range(len(camera_order)):
            refined[time, camera, :3, :3] = body_rotation[time] @ rig[camera]

    diagnostics = {
        "mode": args.mode,
        "consensus_strength": args.consensus_strength,
        "smooth_strength": args.smooth_strength,
        "mean_agreement": float(np.mean(agreement)),
        "median_angular_spread_deg": float(np.degrees(np.median(spread))),
        "max_angular_spread_deg": float(np.degrees(np.max(spread))),
    }
    write_variant(args.source, args.output, refined, camera_order, diagnostics)


if __name__ == "__main__":
    main()
