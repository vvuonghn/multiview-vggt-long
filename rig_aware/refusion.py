"""Pose-consistent point-map re-fusion helpers."""

from __future__ import annotations

import numpy as np


def transform_frame_points(
    points: np.ndarray,
    old_pose: np.ndarray,
    new_pose: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Move a local world point map from ``old_pose`` to ``new_pose``.

    ``points`` and ``old_pose`` are expressed in the original chunk frame.
    ``new_pose`` is the refined camera-to-world pose.  The chunk similarity
    scale must also be applied to camera-relative geometry; composing two
    homogeneous SE(3) matrices alone would silently omit it.
    """
    points = np.asarray(points)
    old_pose = np.asarray(old_pose, dtype=np.float64)
    new_pose = np.asarray(new_pose, dtype=np.float64)
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"point-map scale must be finite and positive, got {scale}")

    old_rotation = old_pose[:3, :3]
    old_center = old_pose[:3, 3]
    new_rotation = new_pose[:3, :3]
    new_center = new_pose[:3, 3]
    camera_points = np.einsum(
        "ij,hwj->hwi", old_rotation.T, points - old_center
    )
    return scale * np.einsum("ij,hwj->hwi", new_rotation, camera_points) + new_center
