"""Image-only multi-camera rotation measurements for rig-aware optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1.0
        result = u @ vt
    return result


def robust_rotation_mean(
    rotations: np.ndarray,
    base_weights: np.ndarray | None = None,
    iterations: int = 8,
    sigma: float = 0.02,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Cauchy IRLS mean on SO(3), including measurement-quality weights."""
    rotations = np.asarray(rotations, dtype=np.float64)
    base = (
        np.ones(len(rotations), dtype=np.float64)
        if base_weights is None
        else np.maximum(np.asarray(base_weights, dtype=np.float64), 1e-12)
    )
    base /= np.mean(base)
    mean = project_so3(np.einsum("n,nij->ij", base, rotations) / np.sum(base))
    weights = base.copy()
    residual = np.zeros(len(rotations), dtype=np.float64)
    for _ in range(max(int(iterations), 1)):
        residual_vectors = Rotation.from_matrix(mean.T[None] @ rotations).as_rotvec()
        residual = np.linalg.norm(residual_vectors, axis=1)
        weights = base / (1.0 + (residual / max(float(sigma), 1e-6)) ** 2)
        tangent = np.average(residual_vectors, axis=0, weights=weights)
        mean = mean @ Rotation.from_rotvec(tangent).as_matrix()
    agreement = float(np.sum(weights) / np.sum(base))
    return mean, agreement, residual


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


def extract_visual_rotation_edges(
    image_root: Path,
    intrinsic_root: Path,
    camera_order: list[str],
    rig: np.ndarray,
    deltas: list[int],
    min_inliers: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Estimate direct body-frame SO(3) edges at one or more temporal scales."""
    import cv2

    # USAC/MAGSAC uses OpenCV's global RNG. Reset it for reproducible visual
    # factors when the same inputs and OpenCV build are used.
    cv2.setRNGSeed(0)
    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    image_lists = [sorted((image_root / camera).glob("*")) for camera in camera_order]
    if not image_lists or any(not paths for paths in image_lists):
        raise FileNotFoundError(f"missing synchronized camera images under {image_root}")
    time_count = min(map(len, image_lists))
    intrinsics = [np.loadtxt(intrinsic_root / f"{camera}.txt") for camera in camera_order]
    features = []
    for paths in image_lists:
        camera_features = []
        for path in paths[:time_count]:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            camera_features.append(([], None) if gray is None else detector.detectAndCompute(gray, None))
        features.append(camera_features)

    edge_a, edge_b, edge_rotation, edge_weight = [], [], [], []
    support_by_delta = {}
    for delta in sorted({int(value) for value in deltas if int(value) > 0}):
        accepted = 0
        for time_a in range(time_count - delta):
            time_b = time_a + delta
            candidates, inlier_weights = [], []
            for camera in range(len(camera_order)):
                kp0, des0 = features[camera][time_a]
                kp1, des1 = features[camera][time_b]
                if des0 is None or des1 is None or len(des0) < 12 or len(des1) < 12:
                    continue
                pairs = matcher.knnMatch(des0, des1, k=2)
                good = [first for first, second in pairs if first.distance < 0.72 * second.distance]
                if len(good) < 12:
                    continue
                points_a = np.float64([kp0[match.queryIdx].pt for match in good])
                points_b = np.float64([kp1[match.trainIdx].pt for match in good])
                essential, mask = cv2.findEssentialMat(
                    points_a,
                    points_b,
                    intrinsics[camera],
                    method=cv2.USAC_MAGSAC,
                    prob=0.999,
                    threshold=1.0,
                )
                if essential is None:
                    continue
                if essential.shape[0] > 3:
                    essential = essential[:3]
                inliers, rotation_10, _, _ = cv2.recoverPose(
                    essential, points_a, points_b, intrinsics[camera], mask=mask
                )
                if inliers < min_inliers:
                    continue
                camera_delta = rotation_10.T
                candidates.append(rig[camera] @ camera_delta @ rig[camera].T)
                inlier_weights.append(float(inliers))
            if not candidates:
                continue
            rotation, agreement, _ = robust_rotation_mean(
                np.stack(candidates), np.asarray(inlier_weights), sigma=0.02 * np.sqrt(delta)
            )
            camera_support = min(1.0, len(candidates) / 3.0)
            quality = agreement * camera_support * min(1.0, np.sum(inlier_weights) / 150.0)
            if quality <= 1e-6:
                continue
            edge_a.append(time_a)
            edge_b.append(time_b)
            edge_rotation.append(rotation)
            edge_weight.append(quality / np.sqrt(delta))
            accepted += 1
        support_by_delta[str(delta)] = accepted

    if not edge_a:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            {"time_count": time_count, "support_by_delta": support_by_delta},
        )
    return (
        np.asarray(edge_a, dtype=np.int64),
        np.asarray(edge_b, dtype=np.int64),
        np.stack(edge_rotation),
        np.asarray(edge_weight, dtype=np.float64),
        {"time_count": time_count, "support_by_delta": support_by_delta},
    )
