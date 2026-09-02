#!/usr/bin/env python3
"""Predict relative vehicle motion from an image sequence only.

The script intentionally does not read poses, calibration, GPS, IMU, or any
other metadata.  It estimates consecutive-frame motion from SIFT matches,
classifies each frame as STOP/STRAIGHT/TURN, and saves:

* a CSV motion profile;
* a PNG containing a relative trajectory and motion timeline.

The trajectory is expressed in visual/relative units.  It is useful for
debugging motion and stationary intervals, but it is not a metric trajectory.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
STATE_COLORS = {
    "stop": "#0000ff",
    "straight": "#00a000",
    "turn": "#ff0000",
}


def get_default_config() -> dict:
    """Return all reusable image-motion defaults in one place."""
    return {
        # Image preprocessing and SIFT matching.
        "max_width": 640,
        "max_frames": 0,
        "sift_features": 5000,
        "sift_contrast_threshold": 0.02,
        "match_ratio": 0.75,
        # Parallel sequence processing. Each worker owns a contiguous range so
        # consecutive frames reuse their SIFT features inside that process.
        "workers": 1,
        "opencv_threads_per_worker": 2,
        # RANSAC and relative-pose validation.
        "min_matches": 30,
        "min_inliers": 10,
        "min_inlier_ratio": 0.15,
        "ransac_threshold_px": 1.5,
        "ransac_probability": 0.999,
        "ransac_max_iterations": 2000,
        "assumed_horizontal_fov_deg": 75.0,
        # Relative trajectory scale.
        "smooth_radius": 2,
        "max_visual_step": 3.0,
        # Geometry-based STOP/STRAIGHT/TURN classification.
        "trajectory_step": 5,
        "trajectory_samples": 5,
        "turn_angle_deg": 165.0,
        "stop_window_frames": 7,
        "stop_position_radius": 0.35,
        "stop_path_length": 0.8,
        "min_turn_frames": 4,
        "merge_turn_gap": 2,
        # Visualization.
        "state_point_marker_size": 0.35,
        "state_point_dpi": 600,
        "heatmap_cmap": "turbo_r",
        "heatmap_point_size": 15.0,
        "heatmap_dpi": 300,
        "overview_plot_dpi": 200,
        # Progress reporting.
        "print_every": 100,
    }


def get_config_from_mapping(values: dict | None) -> dict:
    """Return image-motion config, ignoring unrelated pipeline settings.

    ``Model.motion_aware`` also contains chunk-planning options.  Keeping the
    filtering here lets reconstruction and visualization use this module as
    the single motion source without passing planner-only keys to the motion
    estimator.
    """
    config = get_default_config()
    if values is None:
        return config
    for key in config:
        if key in values:
            config[key] = values[key]
    return config


@dataclass
class PairMotion:
    rotation: np.ndarray
    translation_direction: np.ndarray
    matches: int
    inliers: int
    inlier_ratio: float
    parallax_percent: float
    valid: bool


@dataclass
class MotionResult:
    """Reusable output of image-only motion estimation and classification."""

    pair_motions: list[PairMotion]
    states: np.ndarray
    centers: np.ndarray
    visual_steps: np.ndarray
    interior_angles: np.ndarray
    stop_spreads: np.ndarray
    stop_path_lengths: np.ndarray

    @property
    def pose_valid(self) -> np.ndarray:
        return np.asarray(
            [motion.valid for motion in self.pair_motions],
            dtype=bool,
        )


def _identity_motion() -> PairMotion:
    return PairMotion(
        rotation=np.eye(3, dtype=np.float64),
        translation_direction=np.zeros(3, dtype=np.float64),
        matches=0,
        inliers=0,
        inlier_ratio=0.0,
        parallax_percent=0.0,
        valid=False,
    )


def image_paths_in(directory: Path, max_frames: int = 0) -> list[Path]:
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if max_frames > 0:
        paths = paths[:max_frames]
    if not paths:
        raise ValueError(f"No images found in {directory}")
    return paths


def read_gray(path: Path, max_width: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    if max_width > 0 and image.shape[1] > max_width:
        scale = max_width / float(image.shape[1])
        height = max(1, int(round(image.shape[0] * scale)))
        image = cv2.resize(
            image,
            (max_width, height),
            interpolation=cv2.INTER_AREA,
        )
    return image


def read_poses(path: Path) -> np.ndarray:
    """Read KITTI 3x4 poses for optional visualization only."""
    rows = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4, dtype=np.float64), (len(rows), 1, 1))
    poses[:, :3, :4] = rows
    return poses


def approximate_intrinsic(width: int, height: int, assumed_fov_deg: float) -> np.ndarray:
    """Construct a pinhole intrinsic using only image size and an assumed FOV."""
    fov_rad = math.radians(float(assumed_fov_deg))
    focal = 0.5 * float(width) / math.tan(0.5 * fov_rad)
    return np.asarray(
        [
            [focal, 0.0, 0.5 * (width - 1)],
            [0.0, focal, 0.5 * (height - 1)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _ratio_matches(matcher, descriptors1, descriptors2, ratio: float):
    if descriptors1 is None or descriptors2 is None:
        return []
    candidates = matcher.knnMatch(descriptors1, descriptors2, k=2)
    matches = []
    for candidate in candidates:
        if len(candidate) < 2:
            continue
        first, second = candidate
        if first.distance < float(ratio) * second.distance:
            matches.append(first)
    return matches


def estimate_pair_motion(
    matcher,
    previous_features,
    current_features,
    image_shape: tuple[int, int],
    cfg: dict,
) -> PairMotion:
    """Estimate image-only relative motion between consecutive frames."""
    height, width = image_shape
    previous_keypoints, previous_descriptors = previous_features
    current_keypoints, current_descriptors = current_features
    matches = _ratio_matches(
        matcher,
        previous_descriptors,
        current_descriptors,
        cfg["match_ratio"],
    )
    result = _identity_motion()
    result.matches = len(matches)
    if len(matches) < int(cfg["min_matches"]):
        return result

    previous_points = np.float32(
        [previous_keypoints[match.queryIdx].pt for match in matches]
    )
    current_points = np.float32(
        [current_keypoints[match.trainIdx].pt for match in matches]
    )

    # A calibration-free affine model selects a robust background-flow subset.
    # Its median parallax supplies relative translation scale for monocular T.
    _, affine_mask = cv2.estimateAffinePartial2D(
        previous_points,
        current_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(cfg["ransac_threshold_px"]),
        maxIters=int(cfg["ransac_max_iterations"]),
        confidence=float(cfg["ransac_probability"]),
        refineIters=10,
    )
    if affine_mask is not None:
        flow_mask = affine_mask[:, 0].astype(bool)
    else:
        flow_mask = np.ones(len(matches), dtype=bool)
    if not np.any(flow_mask):
        flow_mask = np.ones(len(matches), dtype=bool)

    flow = current_points[flow_mask] - previous_points[flow_mask]
    parallax_px = float(np.median(np.linalg.norm(flow, axis=1)))
    diagonal = max(math.hypot(width, height), 1.0)
    result.parallax_percent = 100.0 * parallax_px / diagonal

    intrinsic = approximate_intrinsic(
        width,
        height,
        cfg["assumed_horizontal_fov_deg"],
    )
    essential, essential_mask = cv2.findEssentialMat(
        previous_points,
        current_points,
        intrinsic,
        method=cv2.RANSAC,
        prob=float(cfg["ransac_probability"]),
        threshold=float(cfg["ransac_threshold_px"]),
    )
    if essential is None or essential_mask is None:
        return result
    if essential.shape != (3, 3):
        essential = essential[:3, :3]

    try:
        _, rotation, translation, pose_mask = cv2.recoverPose(
            essential,
            previous_points,
            current_points,
            intrinsic,
            mask=essential_mask,
        )
    except cv2.error:
        return result

    result.inliers = int(np.count_nonzero(pose_mask))
    result.inlier_ratio = result.inliers / max(result.matches, 1)
    result.valid = (
        result.inliers >= int(cfg["min_inliers"])
        and result.inlier_ratio >= float(cfg["min_inlier_ratio"])
    )
    if not result.valid:
        return result

    result.rotation = np.asarray(rotation, dtype=np.float64)
    result.translation_direction = np.asarray(
        translation[:, 0], dtype=np.float64
    )
    return result


def _estimate_motion_chunk(
    task: tuple[int, int, list[Path], dict],
) -> tuple[int, list[PairMotion]]:
    """Estimate an inclusive/exclusive range of consecutive-frame motions."""
    start, end, image_paths, cfg = task
    cv2.setNumThreads(max(1, int(cfg["opencv_threads_per_worker"])))
    sift = cv2.SIFT_create(
        nfeatures=int(cfg["sift_features"]),
        contrastThreshold=float(cfg["sift_contrast_threshold"]),
    )
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    previous_image = read_gray(image_paths[start - 1], cfg["max_width"])
    expected_shape = previous_image.shape
    previous_features = sift.detectAndCompute(previous_image, None)
    results: list[PairMotion] = []

    for frame in range(start, end):
        image = read_gray(image_paths[frame], cfg["max_width"])
        if image.shape != expected_shape:
            raise ValueError(
                f"Inconsistent resized image shape at {image_paths[frame]}: "
                f"{image.shape} vs {expected_shape}"
            )
        current_features = sift.detectAndCompute(image, None)
        results.append(
            estimate_pair_motion(
                matcher,
                previous_features,
                current_features,
                image.shape,
                cfg,
            )
        )
        previous_features = current_features
    return start, results


def smooth(values: np.ndarray, radius: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    radius = max(0, int(radius))
    if radius == 0 or len(values) < 3:
        return values.copy()
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / max(radius, 1)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def trajectory_geometry(
    centers: np.ndarray,
    trajectory_step: int,
    trajectory_samples: int,
    stop_window_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure the interior angle and local stability on an X/Z trajectory."""
    xy = np.asarray(centers, dtype=np.float64)[:, [0, 2]]
    count = len(xy)
    interior_angles = np.full(count, 180.0, dtype=np.float64)
    stop_spreads = np.full(count, np.inf, dtype=np.float64)
    stop_path_lengths = np.full(count, np.inf, dtype=np.float64)
    trajectory_step = max(1, int(trajectory_step))
    trajectory_samples = max(1, int(trajectory_samples))
    offsets = trajectory_step * np.arange(1, trajectory_samples + 1)
    maximum_offset = int(offsets[-1])
    stop_window_frames = max(3, int(stop_window_frames))
    if stop_window_frames % 2 == 0:
        stop_window_frames += 1
    stop_radius = stop_window_frames // 2

    for frame in range(count):
        # Fit X(t), Z(t) independently on both sides. With the defaults this uses
        # i + {-25, -20, -15, -10, -5, 0} for the incoming direction and
        # i + {0, 5, 10, 15, 20, 25} for the outgoing direction.
        if frame >= maximum_offset and frame + maximum_offset < count:
            left_indices = np.r_[frame - offsets[::-1], frame].astype(int)
            right_indices = np.r_[frame, frame + offsets].astype(int)
            left_times = left_indices.astype(np.float64) - frame
            right_times = right_indices.astype(np.float64) - frame
            incoming = np.polyfit(left_times, xy[left_indices], 1)[0]
            outgoing = np.polyfit(right_times, xy[right_indices], 1)[0]
        else:
            incoming = np.zeros(2, dtype=np.float64)
            outgoing = np.zeros(2, dtype=np.float64)
        incoming_norm = float(np.linalg.norm(incoming))
        outgoing_norm = float(np.linalg.norm(outgoing))
        if incoming_norm > 1e-9 and outgoing_norm > 1e-9:
            # Both vectors originate at point i. On a straight trajectory the
            # past-facing vector and future-facing vector are opposite: 180 deg.
            left_direction = -incoming
            cosine = float(
                np.clip(
                    np.dot(left_direction, outgoing)
                    / (incoming_norm * outgoing_norm),
                    -1.0,
                    1.0,
                )
            )
            interior_angles[frame] = float(np.degrees(np.arccos(cosine)))

        window_left = frame - stop_radius
        window_right = frame + stop_radius + 1
        if window_left < 0 or window_right > count:
            continue
        local = xy[window_left:window_right]
        local_center = np.mean(local, axis=0)
        stop_spreads[frame] = float(
            np.max(np.linalg.norm(local - local_center, axis=1))
        )
        stop_path_lengths[frame] = float(
            np.sum(np.linalg.norm(np.diff(local, axis=0), axis=1))
        )
    return interior_angles, stop_spreads, stop_path_lengths


def classify_states_from_trajectory(
    interior_angles: np.ndarray,
    stop_spreads: np.ndarray,
    stop_path_lengths: np.ndarray,
    turn_angle_threshold: float,
    stop_position_radius: float,
    stop_path_length: float,
    min_turn_frames: int,
    merge_turn_gap: int,
) -> np.ndarray:
    """Classify only from the geometry of an already estimated trajectory."""
    interior_angles = np.asarray(interior_angles, dtype=np.float64)
    stop_spreads = np.asarray(stop_spreads, dtype=np.float64)
    stop_path_lengths = np.asarray(stop_path_lengths, dtype=np.float64)
    states = np.full(len(interior_angles), "straight", dtype="<U8")
    stopped = (
        stop_spreads <= float(stop_position_radius)
    ) & (
        stop_path_lengths <= float(stop_path_length)
    )
    turning = (~stopped) & (
        interior_angles <= float(turn_angle_threshold)
    )
    states[stopped] = "stop"
    states[turning] = "turn"

    # Join tiny STRAIGHT gaps enclosed by TURN, then reject short TURN spikes.
    for state, start, end in list(state_intervals(states)):
        if (
            state == "straight"
            and end - start <= int(merge_turn_gap)
            and start > 0
            and end < len(states)
            and states[start - 1] == "turn"
            and states[end] == "turn"
        ):
            states[start:end] = "turn"
    for state, start, end in list(state_intervals(states)):
        if state == "turn" and end - start < int(min_turn_frames):
            states[start:end] = "straight"
    if len(states) > 1:
        # Frame zero has no preceding image pair; give it its first measured state.
        states[0] = states[1]
    return states


def state_intervals(states: np.ndarray) -> list[tuple[str, int, int]]:
    if len(states) == 0:
        return []
    intervals = []
    start = 0
    for index in range(1, len(states) + 1):
        if index < len(states) and states[index] == states[start]:
            continue
        intervals.append((str(states[start]), start, index))
        start = index
    return intervals


def draw_state_trajectory(
    axis,
    xy: np.ndarray,
    states: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    marker_size: float = 0.5,
) -> None:
    """Draw state points and emphasize the first/last trajectory positions."""
    xy = np.asarray(xy, dtype=np.float64)
    for state in ("stop", "straight", "turn"):
        selected = states == state
        axis.plot(
            xy[selected, 0],
            xy[selected, 1],
            linestyle="None",
            marker=".",
            markersize=marker_size,
            color=STATE_COLORS[state],
            alpha=1.0,
            zorder=1,
        )
    if len(xy):
        axis.plot(
            xy[0, 0],
            xy[0, 1],
            linestyle="None",
            marker="*",
            markersize=9,
            color="#ff0000",
            zorder=3,
        )
        axis.plot(
            xy[-1, 0],
            xy[-1, 1],
            linestyle="None",
            marker="*",
            markersize=9,
            color="#0000ff",
            zorder=3,
        )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor=STATE_COLORS["straight"],
            markeredgewidth=0,
            color="none",
            markersize=4,
            label="STRAIGHT",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor=STATE_COLORS["turn"],
            markeredgewidth=0,
            color="none",
            markersize=4,
            label="TURN",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor=STATE_COLORS["stop"],
            markeredgewidth=0,
            color="none",
            markersize=4,
            label="STOP",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            markerfacecolor="#ff0000",
            markeredgewidth=0,
            color="none",
            markersize=7,
            label="START",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            markerfacecolor="#0000ff",
            markeredgewidth=0,
            color="none",
            markersize=7,
            label="END",
        ),
    ]
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.axis("equal")
    axis.grid(True, alpha=0.25)
    axis.legend(handles=legend_handles, loc="best", fontsize=8)


def save_state_point_plot(
    path: Path,
    xy: np.ndarray,
    states: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    marker_size: float = 0.35,
    dpi: int = 600,
) -> None:
    """Save a high-resolution, point-only trajectory plot."""
    figure, axis = plt.subplots(figsize=(12, 12))
    draw_state_trajectory(
        axis,
        xy,
        states,
        x_label,
        y_label,
        title,
        marker_size=marker_size,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=int(dpi), bbox_inches="tight")
    plt.close(figure)


def save_angle_heatmap(
    path: Path,
    predicted_xy: np.ndarray,
    interior_angles: np.ndarray,
    gt_xy: np.ndarray | None = None,
    turn_threshold: float = 165.0,
    cmap: str = "turbo_r",
    point_size: float = 15.0,
    dpi: int = 300,
) -> None:
    """Color every trajectory point by its interior angle in [0, 180] degrees."""
    predicted_xy = np.asarray(predicted_xy, dtype=np.float64)
    interior_angles = np.clip(
        np.asarray(interior_angles, dtype=np.float64),
        0.0,
        180.0,
    )
    column_count = 2 if gt_xy is not None else 1
    figure, axes = plt.subplots(
        1,
        column_count,
        figsize=(20, 10) if gt_xy is not None else (11, 10),
        squeeze=False,
    )
    axes = axes[0]
    trajectories = [
        (
            axes[0],
            predicted_xy,
            "Predicted trajectory",
            "Relative X [visual units]",
            "Relative Z [visual units]",
        )
    ]
    if gt_xy is not None:
        trajectories.append(
            (axes[1], np.asarray(gt_xy), "GT trajectory", "GT X [m]", "GT Z [m]")
        )

    heatmap = None
    for axis, xy, title, x_label, y_label in trajectories:
        heatmap = axis.scatter(
            xy[:, 0],
            xy[:, 1],
            c=interior_angles,
            cmap=cmap,
            vmin=0.0,
            vmax=180.0,
            marker=".",
            s=float(point_size),
            linewidths=0,
        )
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.axis("equal")
        axis.grid(True, alpha=0.2)

    threshold = float(np.clip(turn_threshold, 0.0, 180.0))
    colorbar_ticks = sorted(set(np.arange(0, 181, 20).tolist() + [threshold]))
    colorbar = figure.colorbar(
        heatmap,
        ax=list(axes[:column_count]),
        ticks=colorbar_ticks,
        fraction=0.035,
        pad=0.03,
    )
    colorbar.set_label("Interior angle [deg] · 0° sharp turn · 180° straight")
    colorbar.ax.axhline(threshold, color="black", linewidth=2.0)
    colorbar.ax.set_title(f"TURN ≤ {threshold:g}°", fontsize=9, pad=8)
    figure.suptitle("Trajectory interior-angle heatmap (one point per timestep)")
    figure.savefig(path, dpi=int(dpi), bbox_inches="tight")
    plt.close(figure)


def save_intervals_csv(path: Path, states: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["interval_id", "state", "start_frame", "end_frame_exclusive", "frames"])
        for interval_id, (state, start, end) in enumerate(state_intervals(states)):
            writer.writerow([interval_id, state, start, end, end - start])


def build_relative_trajectory(
    motions: list[PairMotion],
    smoothed_parallax_percent: np.ndarray,
    max_visual_step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Chain every estimated R/T before assigning any motion state."""
    centers = np.zeros((len(motions), 3), dtype=np.float64)
    step_lengths = np.zeros(len(motions), dtype=np.float64)
    pose_valid = np.asarray([motion.valid for motion in motions], dtype=bool)
    usable = pose_valid & (smoothed_parallax_percent > 1e-9)
    typical_values = smoothed_parallax_percent[usable]
    typical_step = (
        float(np.median(typical_values)) if len(typical_values) else 1.0
    )
    typical_step = max(typical_step, 1e-9)
    step_lengths[pose_valid] = np.clip(
        smoothed_parallax_percent[pose_valid] / typical_step,
        0.0,
        float(max_visual_step),
    )

    world_from_camera = np.eye(3, dtype=np.float64)
    for frame in range(1, len(motions)):
        motion = motions[frame]
        if motion.valid:
            world_from_camera = world_from_camera @ motion.rotation.T
        direction = motion.translation_direction
        norm = float(np.linalg.norm(direction))
        if motion.valid and norm > 1e-12 and step_lengths[frame] > 0.0:
            centers[frame] = (
                centers[frame - 1]
                - step_lengths[frame]
                * world_from_camera
                @ (direction / norm)
            )
        else:
            centers[frame] = centers[frame - 1]
    return centers, step_lengths


def estimate_sequence_motion(
    image_paths: list[Path],
    config: dict | None = None,
) -> MotionResult:
    """Estimate a full trajectory, then classify its geometry.

    This is the reusable API. ``config`` may override any key returned by
    :func:`get_default_config`; filesystem paths and output rendering stay in
    the CLI layer.
    """
    if not image_paths:
        raise ValueError("image_paths must not be empty")
    cfg = get_config_from_mapping(config)

    workers = max(1, int(cfg["workers"]))
    workers = min(workers, max(1, len(image_paths) - 1))
    print_every = int(cfg["print_every"])

    if workers == 1 or len(image_paths) == 1:
        first_image = read_gray(image_paths[0], cfg["max_width"])
        sift = cv2.SIFT_create(
            nfeatures=int(cfg["sift_features"]),
            contrastThreshold=float(cfg["sift_contrast_threshold"]),
        )
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        previous_features = sift.detectAndCompute(first_image, None)
        motions = [_identity_motion()]

        for frame, path in enumerate(image_paths[1:], start=1):
            image = read_gray(path, cfg["max_width"])
            if image.shape != first_image.shape:
                raise ValueError(
                    f"Inconsistent resized image shape at {path}: "
                    f"{image.shape} vs {first_image.shape}"
                )
            current_features = sift.detectAndCompute(image, None)
            motions.append(
                estimate_pair_motion(
                    matcher,
                    previous_features,
                    current_features,
                    image.shape,
                    cfg,
                )
            )
            previous_features = current_features
            if frame == len(image_paths) - 1 or (
                print_every > 0 and frame % print_every == 0
            ):
                print(f"[ImageMotion] processed {frame + 1}/{len(image_paths)}")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        pair_count = len(image_paths) - 1
        # One contiguous chunk per worker maximizes feature reuse and avoids
        # rereading boundary images when the full CPU count is requested.
        chunk_count = min(pair_count, workers)
        chunk_size = math.ceil(pair_count / chunk_count)
        tasks = []
        for start in range(1, len(image_paths), chunk_size):
            end = min(len(image_paths), start + chunk_size)
            tasks.append((start, end, image_paths, cfg))

        motion_slots: list[PairMotion | None] = [None] * len(image_paths)
        motion_slots[0] = _identity_motion()
        processed = 1
        print(
            f"[ImageMotion] parallel workers={workers}, chunks={len(tasks)}, "
            f"OpenCV threads/worker={cfg['opencv_threads_per_worker']}"
        )
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_estimate_motion_chunk, task) for task in tasks]
            for future in as_completed(futures):
                start, chunk_motions = future.result()
                motion_slots[start:start + len(chunk_motions)] = chunk_motions
                processed += len(chunk_motions)
                print(f"[ImageMotion] processed {processed}/{len(image_paths)}")

        if any(motion is None for motion in motion_slots):
            raise RuntimeError("Parallel motion estimation left unprocessed frames")
        motions = [motion for motion in motion_slots if motion is not None]

    smoothed_parallax = smooth(
        np.asarray([motion.parallax_percent for motion in motions]),
        cfg["smooth_radius"],
    )
    centers, visual_steps = build_relative_trajectory(
        motions,
        smoothed_parallax,
        cfg["max_visual_step"],
    )
    interior_angles, stop_spreads, stop_path_lengths = trajectory_geometry(
        centers,
        cfg["trajectory_step"],
        cfg["trajectory_samples"],
        cfg["stop_window_frames"],
    )
    states = classify_states_from_trajectory(
        interior_angles,
        stop_spreads,
        stop_path_lengths,
        cfg["turn_angle_deg"],
        cfg["stop_position_radius"],
        cfg["stop_path_length"],
        cfg["min_turn_frames"],
        cfg["merge_turn_gap"],
    )
    return MotionResult(
        pair_motions=motions,
        states=states,
        centers=centers,
        visual_steps=visual_steps,
        interior_angles=interior_angles,
        stop_spreads=stop_spreads,
        stop_path_lengths=stop_path_lengths,
    )


def save_csv(
    path: Path,
    motions: list[PairMotion],
    states: np.ndarray,
    centers: np.ndarray,
    step_lengths: np.ndarray,
    interior_angles: np.ndarray,
    stop_spreads: np.ndarray,
    stop_path_lengths: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "state",
                "motion_valid",
                "matches",
                "inliers",
                "inlier_ratio",
                "parallax_percent",
                "visual_step",
                "relative_x",
                "relative_y",
                "relative_z",
                "trajectory_interior_angle_deg",
                "stop_window_spread",
                "stop_window_path_length",
            ]
        )
        for frame, motion in enumerate(motions):
            writer.writerow(
                [
                    frame,
                    states[frame],
                    int(motion.valid),
                    motion.matches,
                    motion.inliers,
                    f"{motion.inlier_ratio:.8g}",
                    f"{motion.parallax_percent:.8g}",
                    f"{step_lengths[frame]:.8g}",
                    f"{centers[frame, 0]:.8g}",
                    f"{centers[frame, 1]:.8g}",
                    f"{centers[frame, 2]:.8g}",
                    f"{interior_angles[frame]:.8g}",
                    f"{stop_spreads[frame]:.8g}",
                    f"{stop_path_lengths[frame]:.8g}",
                ]
            )


def save_plot(
    path: Path,
    image_dir: Path,
    states: np.ndarray,
    interior_angles: np.ndarray,
    stop_path_lengths: np.ndarray,
    valid: np.ndarray,
    centers: np.ndarray,
    cfg: dict,
    gt_poses: np.ndarray | None = None,
) -> None:
    column_count = 3 if gt_poses is not None else 2
    fig, axes = plt.subplots(
        1,
        column_count,
        figsize=(23 if gt_poses is not None else 17, 7.5),
    )
    trajectory_axis = axes[0]
    timeline_axis = axes[1]

    draw_state_trajectory(
        trajectory_axis,
        centers[:, [0, 2]],
        states,
        "Relative X [visual units]",
        "Relative Z [visual units]",
        "Predicted relative trajectory (non-metric)",
    )
    save_state_point_plot(
        path.with_name(f"{path.stem}_pred_point.png"),
        centers[:, [0, 2]],
        states,
        "Relative X [visual units]",
        "Relative Z [visual units]",
        "Predicted state per timestep on predicted trajectory",
        marker_size=cfg["state_point_marker_size"],
        dpi=cfg["state_point_dpi"],
    )

    frames = np.arange(len(states))
    for state, start, end in state_intervals(states):
        timeline_axis.axvspan(
            start,
            end,
            color=STATE_COLORS[state],
            alpha=0.13,
        )
    angle_line = timeline_axis.plot(
        frames,
        interior_angles,
        color="#dc2626",
        linewidth=1.4,
        label="Trajectory interior angle",
    )[0]
    timeline_axis.axhline(
        cfg["turn_angle_deg"],
        color="#f59e0b",
        linestyle="--",
        linewidth=1.0,
        label="TURN threshold",
    )
    timeline_axis.set_xlabel("Frame")
    timeline_axis.set_ylabel("Trajectory interior angle [deg]", color="#dc2626")
    timeline_axis.tick_params(axis="y", labelcolor="#dc2626")
    timeline_axis.grid(True, alpha=0.25)

    stop_axis = timeline_axis.twinx()
    stop_line = stop_axis.plot(
        frames,
        stop_path_lengths,
        color="#2563eb",
        linewidth=1.1,
        alpha=0.85,
        label="Local path length",
    )[0]
    stop_axis.axhline(
        cfg["stop_path_length"],
        color="#64748b",
        linestyle=":",
        linewidth=1.0,
    )
    stop_axis.set_ylabel("Local trajectory motion [visual units]", color="#2563eb")
    stop_axis.tick_params(axis="y", labelcolor="#2563eb")
    invalid = ~valid
    if np.any(invalid):
        timeline_axis.scatter(
            frames[invalid],
            np.zeros(np.count_nonzero(invalid)),
            marker="x",
            s=12,
            color="#0f172a",
            label="Invalid R/T",
            zorder=4,
        )
    timeline_axis.set_title("Image-only motion timeline")
    timeline_axis.legend(
        [angle_line, stop_line],
        ["Trajectory interior angle", "Local path length"],
        loc="upper right",
        fontsize=8,
    )

    gt_xz = None
    if gt_poses is not None:
        gt_axis = axes[2]
        gt_xz = gt_poses[:, [0, 2], 3]
        draw_state_trajectory(
            gt_axis,
            gt_xz,
            states,
            "GT X [m]",
            "GT Z [m]",
            "Predicted states on GT trajectory (visualization only)",
        )

        # A separate high-resolution view makes individual timesteps visible
        # when zooming. It intentionally contains points only: no connecting line.
        save_state_point_plot(
            path.with_name(f"{path.stem}_gt_points.png"),
            gt_xz,
            states,
            "GT X [m]",
            "GT Z [m]",
            "Predicted state per timestep on GT trajectory",
            marker_size=cfg["state_point_marker_size"],
            dpi=cfg["state_point_dpi"],
        )

    save_angle_heatmap(
        path.with_name("heatmap.png"),
        centers[:, [0, 2]],
        interior_angles,
        gt_xz,
        cfg["turn_angle_deg"],
        cmap=cfg["heatmap_cmap"],
        point_size=cfg["heatmap_point_size"],
        dpi=cfg["heatmap_dpi"],
    )

    counts = {state: int(np.sum(states == state)) for state in STATE_COLORS}
    fig.suptitle(
        f"Image-only vehicle motion · {image_dir}\n"
        f"STOP={counts['stop']} · STRAIGHT={counts['straight']} · "
        f"TURN={counts['turn']} · valid_R/T={int(np.sum(valid))}/{len(valid)}",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.012,
        "Prediction uses images only; trajectory scale is relative and intrinsics are "
        "approximated from image size/FOV. GT pose, when supplied, is visualization-only.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    fig.savefig(path, dpi=int(cfg["overview_plot_dpi"]), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    defaults = get_default_config()
    parser = argparse.ArgumentParser(
        description="Predict STOP/STRAIGHT/TURN and a relative trajectory from images only."
    )
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("exps/kitti-debug/motion.png"),
        help="Output PNG path (default: exps/kitti-debug/motion.png)",
    )
    parser.add_argument(
        "--poses",
        type=Path,
        default=None,
        help="Optional KITTI poses used only to visualize predicted states on GT trajectory",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Output CSV path; defaults to OUTPUT with a .csv suffix",
    )
    parser.add_argument("--max_width", type=int, default=defaults["max_width"])
    parser.add_argument("--max_frames", type=int, default=defaults["max_frames"])
    parser.add_argument("--sift_features", type=int, default=defaults["sift_features"])
    parser.add_argument(
        "--workers",
        type=int,
        default=defaults["workers"],
        help="Number of parallel processes used for consecutive-frame motion",
    )
    parser.add_argument(
        "--opencv_threads_per_worker",
        type=int,
        default=defaults["opencv_threads_per_worker"],
        help="OpenCV CPU threads inside each motion worker",
    )
    parser.add_argument(
        "--sift_contrast_threshold",
        type=float,
        default=defaults["sift_contrast_threshold"],
    )
    parser.add_argument("--match_ratio", type=float, default=defaults["match_ratio"])
    parser.add_argument("--min_matches", type=int, default=defaults["min_matches"])
    parser.add_argument("--min_inliers", type=int, default=defaults["min_inliers"])
    parser.add_argument(
        "--min_inlier_ratio", type=float, default=defaults["min_inlier_ratio"]
    )
    parser.add_argument(
        "--ransac_threshold_px",
        type=float,
        default=defaults["ransac_threshold_px"],
    )
    parser.add_argument(
        "--ransac_probability",
        type=float,
        default=defaults["ransac_probability"],
    )
    parser.add_argument(
        "--ransac_max_iterations",
        type=int,
        default=defaults["ransac_max_iterations"],
    )
    parser.add_argument(
        "--assumed_horizontal_fov_deg",
        type=float,
        default=defaults["assumed_horizontal_fov_deg"],
        help="Image-only focal-length assumption used only for approximate R/T",
    )
    parser.add_argument(
        "--trajectory_step",
        type=int,
        default=defaults["trajectory_step"],
        help="Frame spacing between trajectory samples on each side of point i",
    )
    parser.add_argument(
        "--trajectory_samples",
        type=int,
        default=defaults["trajectory_samples"],
        help="Number of left/right samples used to fit each trajectory direction",
    )
    parser.add_argument(
        "--turn_angle_deg",
        type=float,
        default=defaults["turn_angle_deg"],
        help="Maximum interior trajectory angle classified as TURN; straight is 180 deg",
    )
    parser.add_argument(
        "--stop_window_frames",
        type=int,
        default=defaults["stop_window_frames"],
        help="Odd number of neighboring trajectory points used for STOP",
    )
    parser.add_argument(
        "--stop_position_radius",
        type=float,
        default=defaults["stop_position_radius"],
        help="Maximum position spread in visual units inside a STOP window",
    )
    parser.add_argument(
        "--stop_path_length",
        type=float,
        default=defaults["stop_path_length"],
        help="Maximum accumulated trajectory motion inside a STOP window",
    )
    parser.add_argument(
        "--min_turn_frames", type=int, default=defaults["min_turn_frames"]
    )
    parser.add_argument(
        "--merge_turn_gap", type=int, default=defaults["merge_turn_gap"]
    )
    parser.add_argument(
        "--smooth_radius", type=int, default=defaults["smooth_radius"]
    )
    parser.add_argument(
        "--max_visual_step", type=float, default=defaults["max_visual_step"]
    )
    parser.add_argument(
        "--state_point_marker_size",
        type=float,
        default=defaults["state_point_marker_size"],
    )
    parser.add_argument(
        "--state_point_dpi", type=int, default=defaults["state_point_dpi"]
    )
    parser.add_argument(
        "--heatmap_cmap", type=str, default=defaults["heatmap_cmap"]
    )
    parser.add_argument(
        "--heatmap_point_size", type=float, default=defaults["heatmap_point_size"]
    )
    parser.add_argument(
        "--heatmap_dpi", type=int, default=defaults["heatmap_dpi"]
    )
    parser.add_argument(
        "--overview_plot_dpi", type=int, default=defaults["overview_plot_dpi"]
    )
    parser.add_argument("--print_every", type=int, default=defaults["print_every"])
    return parser.parse_args()


def get_config_from_args(args: argparse.Namespace) -> dict:
    """Overlay CLI values on reusable defaults without path/output arguments."""
    config = get_default_config()
    for name in config:
        if hasattr(args, name):
            config[name] = getattr(args, name)
    return config


def main() -> None:
    args = parse_args()
    cfg = get_config_from_args(args)
    image_dir = args.image_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else output.with_suffix(".csv")
    )
    intervals_path = output.with_name(f"{output.stem}_intervals.csv")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if image_dir == output.parent or image_dir in output.parents:
        raise ValueError("Refusing to write motion outputs into the source image directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    intervals_path.parent.mkdir(parents=True, exist_ok=True)

    paths = image_paths_in(image_dir, cfg["max_frames"])
    gt_poses = None
    if args.poses is not None:
        gt_poses = read_poses(args.poses.expanduser().resolve())
        if len(gt_poses) < len(paths):
            raise ValueError(
                f"GT pose count ({len(gt_poses)}) is smaller than image count ({len(paths)})"
            )
        gt_poses = gt_poses[: len(paths)]
        print(
            f"[ImageMotion] GT visualization={args.poses} "
            "(not used for prediction)"
        )
    print(f"[ImageMotion] images={len(paths)} source={image_dir}")
    result = estimate_sequence_motion(paths, cfg)
    save_csv(
        csv_path,
        result.pair_motions,
        result.states,
        result.centers,
        result.visual_steps,
        result.interior_angles,
        result.stop_spreads,
        result.stop_path_lengths,
    )
    save_intervals_csv(intervals_path, result.states)
    save_plot(
        output,
        image_dir,
        result.states,
        result.interior_angles,
        result.stop_path_lengths,
        result.pose_valid,
        result.centers,
        cfg,
        gt_poses=gt_poses,
    )

    counts = {
        state: int(np.sum(result.states == state)) for state in STATE_COLORS
    }
    print(
        f"[ImageMotion] STOP={counts['stop']} "
        f"STRAIGHT={counts['straight']} TURN={counts['turn']} "
        f"valid_R/T={int(np.sum(result.pose_valid))}/{len(result.pose_valid)}"
    )
    print(f"[ImageMotion] wrote {csv_path}")
    print(f"[ImageMotion] wrote {intervals_path}")
    print(f"[ImageMotion] wrote {output}")


if __name__ == "__main__":
    main()

