"""Image-only multi-camera rotation measurements for rig-aware optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _ratio_match_map(matcher, descriptors_a, descriptors_b, ratio: float = 0.72) -> dict[int, int]:
    """Return Lowe-ratio matches as a query-to-train index map."""
    if descriptors_a is None or descriptors_b is None:
        return {}
    output = {}
    for pair in matcher.knnMatch(descriptors_a, descriptors_b, k=2):
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < float(ratio) * second.distance:
            output[first.queryIdx] = first.trainIdx
    return output


def reciprocal_ratio_matches(matcher, descriptors_a, descriptors_b, ratio: float = 0.72):
    """Keep descriptor correspondences that pass the ratio test both ways."""
    forward = _ratio_match_map(matcher, descriptors_a, descriptors_b, ratio)
    backward = _ratio_match_map(matcher, descriptors_b, descriptors_a, ratio)
    return [(query, train) for query, train in forward.items() if backward.get(train) == query]


def spatial_coverage(points: np.ndarray, image_shape: tuple[int, int], rows: int = 3, cols: int = 4) -> float:
    """Fraction of image grid cells containing at least one geometric inlier."""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return 0.0
    height, width = image_shape
    x = np.clip((points[:, 0] * cols / max(float(width), 1.0)).astype(int), 0, cols - 1)
    y = np.clip((points[:, 1] * rows / max(float(height), 1.0)).astype(int), 0, rows - 1)
    return float(len(np.unique(y * cols + x)) / (rows * cols))


def cycle_consistency_weights(
    edge_a: np.ndarray,
    edge_b: np.ndarray,
    rotations: np.ndarray,
    base_weights: np.ndarray,
    sigma_per_step: float = 0.012,
) -> tuple[np.ndarray, dict]:
    """Downweight long SO(3) edges that disagree with a two-edge temporal path."""
    edge_a = np.asarray(edge_a, dtype=np.int64)
    edge_b = np.asarray(edge_b, dtype=np.int64)
    rotations = np.asarray(rotations, dtype=np.float64)
    weights = np.asarray(base_weights, dtype=np.float64).copy()
    lookup = {(int(a), int(b)): idx for idx, (a, b) in enumerate(zip(edge_a, edge_b))}
    errors = []
    error_by_index = {}
    for idx, (a_value, b_value) in enumerate(zip(edge_a, edge_b)):
        a, b = int(a_value), int(b_value)
        delta = b - a
        if delta < 2:
            continue
        midpoint = a + delta // 2
        left = lookup.get((a, midpoint))
        right = lookup.get((midpoint, b))
        if left is None or right is None:
            continue
        composed = rotations[left] @ rotations[right]
        error = float(Rotation.from_matrix(rotations[idx].T @ composed).magnitude())
        errors.append(error)
        error_by_index[idx] = error

    rejected = 0
    thresholds = {}
    for delta in sorted(set((edge_b - edge_a).tolist())):
        indices = [
            idx for idx in error_by_index if int(edge_b[idx] - edge_a[idx]) == int(delta)
        ]
        if indices:
            values = np.asarray([error_by_index[idx] for idx in indices])
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            # This is estimated entirely from visual cycles. The small floor
            # prevents numerical differences in nearly perfect cycles from
            # becoming an accidental hard gate.
            threshold = max(
                median + 4.0 * 1.4826 * mad,
                float(sigma_per_step) * 0.25 * np.sqrt(float(delta)),
            )
            thresholds[str(int(delta))] = float(np.degrees(threshold))
            for idx in indices:
                error = error_by_index[idx]
                if error > threshold:
                    weights[idx] = 0.0
                    rejected += 1
                else:
                    consistency = 1.0 / (1.0 + (error / max(threshold, 1e-6)) ** 2)
                    weights[idx] *= consistency

        # Matching quality should rank factors within a temporal scale, not
        # silently remove that scale from the pose graph. Preserve the intended
        # 1/sqrt(delta) information schedule after rejecting bad cycles.
        scale_indices = np.flatnonzero((edge_b - edge_a) == delta)
        positive = scale_indices[weights[scale_indices] > 0.0]
        if len(positive):
            weights[positive] *= (1.0 / np.sqrt(float(delta))) / np.mean(weights[positive])
    diagnostics = {
        "cycle_checked": len(error_by_index),
        "cycle_rejected": rejected,
        "cycle_threshold_deg_by_delta": thresholds,
        "cycle_median_error_deg": float(np.degrees(np.median(errors))) if errors else 0.0,
        "cycle_max_error_deg": float(np.degrees(np.max(errors))) if errors else 0.0,
    }
    return weights, diagnostics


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
    sigma: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Adaptive Cauchy IRLS mean on SO(3).

    When ``sigma`` is omitted, the scale is estimated from the residuals at
    every iteration using MAD.  This keeps the estimator data-adaptive rather
    than tying it to a dataset-specific angular threshold.
    """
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
        if sigma is None:
            median = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median)))
            # The percentile fallback is useful when all residuals are nearly
            # identical, where MAD alone would otherwise create a hard gate.
            robust_scale = max(
                1.4826 * mad,
                float(np.percentile(residual, 75)) / 1.349,
                1e-4,
            )
        else:
            robust_scale = max(float(sigma), 1e-6)
        weights = base / (1.0 + (residual / robust_scale) ** 2)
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
    min_inliers: int | None = None,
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
    image_shapes = []
    for paths in image_lists:
        camera_features = []
        camera_shape = None
        for path in paths[:time_count]:
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is not None and camera_shape is None:
                camera_shape = gray.shape
            camera_features.append(([], None) if gray is None else detector.detectAndCompute(gray, None))
        features.append(camera_features)
        image_shapes.append(camera_shape)

    edge_a, edge_b, edge_rotation, edge_weight = [], [], [], []
    coverage_values, inlier_ratio_values = [], []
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
                matches = reciprocal_ratio_matches(matcher, des0, des1)
                if len(matches) < 8:
                    continue
                points_a = np.float64([kp0[query].pt for query, _ in matches])
                points_b = np.float64([kp1[train].pt for _, train in matches])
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
                recovered = []
                for row in range(0, essential.shape[0], 3):
                    try:
                        recovered.append(
                            cv2.recoverPose(
                                essential[row : row + 3],
                                points_a,
                                points_b,
                                intrinsics[camera],
                                mask=mask.copy(),
                            )
                        )
                    except cv2.error:
                        continue
                if not recovered:
                    continue
                inliers, rotation_10, _, pose_mask = max(recovered, key=lambda result: result[0])
                # If no explicit threshold is requested, derive the minimum
                # support from the number of tentative matches.  This avoids
                # a fixed inlier count being overfit to one camera/dataset.
                required_inliers = (
                    int(min_inliers)
                    if min_inliers is not None
                    else max(8, int(np.ceil(2.0 * np.sqrt(len(matches)))))
                )
                if inliers < required_inliers:
                    continue
                inlier_mask = pose_mask.ravel().astype(bool)
                coverage = spatial_coverage(points_a[inlier_mask], image_shapes[camera])
                inlier_ratio = float(inliers) / max(len(matches), 1)
                if coverage < 2.0 / 12.0:
                    continue
                camera_delta = rotation_10.T
                candidates.append(rig[camera] @ camera_delta @ rig[camera].T)
                inlier_weights.append(float(inliers) * np.sqrt(inlier_ratio * coverage))
                coverage_values.append(coverage)
                inlier_ratio_values.append(inlier_ratio)
            if not candidates:
                continue
            rotation, agreement, _ = robust_rotation_mean(
                np.stack(candidates), np.asarray(inlier_weights)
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
    edge_a_array = np.asarray(edge_a, dtype=np.int64)
    edge_b_array = np.asarray(edge_b, dtype=np.int64)
    edge_rotation_array = np.stack(edge_rotation)
    edge_weight_array, cycle_diagnostics = cycle_consistency_weights(
        edge_a_array,
        edge_b_array,
        edge_rotation_array,
        np.asarray(edge_weight, dtype=np.float64),
    )
    return (
        edge_a_array,
        edge_b_array,
        edge_rotation_array,
        edge_weight_array,
        {
            "time_count": time_count,
            "support_by_delta": support_by_delta,
            "mean_inlier_coverage": float(np.mean(coverage_values)) if coverage_values else 0.0,
            "mean_inlier_ratio": float(np.mean(inlier_ratio_values)) if inlier_ratio_values else 0.0,
            **cycle_diagnostics,
        },
    )


def extract_visual_translation_directions(
    image_root: Path,
    intrinsic_root: Path,
    camera_order: list[str],
    rig: np.ndarray,
    deltas: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract image-only unit translation directions.

    Essential-matrix translation has unknown scale, so this intentionally
    returns directions only.  Directions are later solved jointly with one
    latent distance per temporal edge; no metric threshold is introduced.
    """
    import cv2

    cv2.setRNGSeed(0)
    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    image_lists = [sorted((image_root / camera).glob("*")) for camera in camera_order]
    if not image_lists or any(not paths for paths in image_lists):
        return (np.empty(0, dtype=np.int64),) * 2 + (
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    time_count = min(map(len, image_lists))
    intrinsics = [np.loadtxt(intrinsic_root / f"{camera}.txt") for camera in camera_order]
    features = []
    for paths in image_lists:
        features.append([
            ([], None) if (img := cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)) is None
            else detector.detectAndCompute(img, None)
            for path in paths[:time_count]
        ])
    edge_a, edge_b, directions, weights = [], [], [], []
    for delta in sorted({int(v) for v in deltas if int(v) > 0}):
        for a in range(time_count - delta):
            b = a + delta
            candidates, candidate_weights = [], []
            for camera in range(len(camera_order)):
                kp0, des0 = features[camera][a]
                kp1, des1 = features[camera][b]
                if des0 is None or des1 is None:
                    continue
                matches = reciprocal_ratio_matches(matcher, des0, des1)
                if len(matches) < 8:
                    continue
                pa = np.float64([kp0[q].pt for q, _ in matches])
                pb = np.float64([kp1[t].pt for _, t in matches])
                essential, mask = cv2.findEssentialMat(
                    pa, pb, intrinsics[camera], method=cv2.USAC_MAGSAC,
                    prob=0.999, threshold=1.0,
                )
                if essential is None:
                    continue
                recovered = []
                for row in range(0, essential.shape[0], 3):
                    try:
                        recovered.append(cv2.recoverPose(
                            essential[row:row + 3], pa, pb,
                            intrinsics[camera], mask=mask.copy()
                        ))
                    except cv2.error:
                        pass
                if not recovered:
                    continue
                inliers, rot, trans, pose_mask = max(recovered, key=lambda x: x[0])
                required = max(8, int(np.ceil(2.0 * np.sqrt(len(matches)))))
                if inliers < required:
                    continue
                direction = rig[camera] @ (-rot.T @ trans.reshape(3))
                norm = np.linalg.norm(direction)
                if norm < 1e-8:
                    continue
                candidates.append(direction / norm)
                candidate_weights.append(float(inliers) * np.sqrt(float(inliers) / len(matches)))
            if not candidates:
                continue
            # Robust Euclidean direction consensus; sign is fixed by recoverPose.
            mean = np.average(np.stack(candidates), axis=0, weights=candidate_weights)
            mean /= max(np.linalg.norm(mean), 1e-8)
            residual = 1.0 - np.clip(np.stack(candidates) @ mean, -1.0, 1.0)
            med = float(np.median(residual))
            mad = float(np.median(np.abs(residual - med)))
            scale = max(1.4826 * mad, float(np.percentile(residual, 75)) / 1.349, 1e-4)
            robust = np.asarray(candidate_weights) / (1.0 + (residual / scale) ** 2)
            mean = np.average(np.stack(candidates), axis=0, weights=robust)
            mean /= max(np.linalg.norm(mean), 1e-8)
            edge_a.append(a); edge_b.append(b); directions.append(mean)
            weights.append(float(np.sum(robust)) / np.sqrt(float(delta)))
    return (np.asarray(edge_a, dtype=np.int64), np.asarray(edge_b, dtype=np.int64),
            np.asarray(directions, dtype=np.float64).reshape(-1, 3),
            np.asarray(weights, dtype=np.float64))
