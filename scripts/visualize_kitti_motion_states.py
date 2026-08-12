#!/usr/bin/env python3
"""Visualize image-derived motion states together with KITTI ground-truth poses."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")

import cv2
import matplotlib.pyplot as plt
import numpy as np


def read_calibration(path: Path, camera: str) -> np.ndarray:
    prefix = f"{camera}:"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            projection = np.asarray(
                [float(value) for value in line.split()[1:]], dtype=np.float64
            ).reshape(3, 4)
            return projection[:, :3]
    raise ValueError(f"{camera} not found in {path}")


def read_poses(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4, dtype=np.float64), (len(rows), 1, 1))
    poses[:, :3, :4] = rows
    return poses


def read_loop_closures(path: Path | None) -> list[tuple[int, int, float]]:
    if path is None:
        return []
    pairs = []
    in_pairs = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "# Loop pairs:":
            in_pairs = True
            continue
        if line.strip() == "# Image path list:":
            break
        if not in_pairs or not line.strip() or line.lstrip().startswith("#"):
            continue
        values = [value.strip() for value in line.split(",")]
        if len(values) == 3:
            pairs.append((int(values[0]), int(values[1]), float(values[2])))
    return pairs


def read_gray(path: Path, max_width: int) -> tuple[np.ndarray, float]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    scale = 1.0
    if max_width > 0 and image.shape[1] > max_width:
        scale = max_width / float(image.shape[1])
        height = max(1, int(round(image.shape[0] * scale)))
        image = cv2.resize(image, (max_width, height), interpolation=cv2.INTER_AREA)
    return image, scale


def estimate_motion(
    sift: cv2.SIFT,
    matcher: cv2.BFMatcher,
    previous_features,
    current_features,
    intrinsic: np.ndarray,
) -> tuple[float, int, float, np.ndarray, np.ndarray]:
    identity = np.eye(3, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    previous_keypoints, previous_descriptors = previous_features
    current_keypoints, current_descriptors = current_features
    if previous_descriptors is None or current_descriptors is None:
        return 0.0, 0, 0.0, identity, zero

    candidates = matcher.knnMatch(previous_descriptors, current_descriptors, k=2)
    matches = [
        first
        for first, second in candidates
        if first.distance < 0.75 * second.distance
    ]
    if len(matches) < 30:
        return 0.0, len(matches), 0.0, identity, zero

    previous_points = np.float32(
        [previous_keypoints[match.queryIdx].pt for match in matches]
    )
    current_points = np.float32(
        [current_keypoints[match.trainIdx].pt for match in matches]
    )
    essential, essential_mask = cv2.findEssentialMat(
        previous_points,
        current_points,
        intrinsic,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.5,
    )
    if essential is None:
        return 0.0, len(matches), 0.0, identity, zero
    if essential.shape != (3, 3):
        essential = essential[:3, :3]

    inlier_count, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        previous_points,
        current_points,
        intrinsic,
        mask=essential_mask,
    )
    geometric_inliers = int(np.count_nonzero(pose_mask))
    inlier_ratio = geometric_inliers / max(len(matches), 1)
    if inlier_count < 10 or inlier_ratio < 0.15:
        return 0.0, len(matches), inlier_ratio, identity, zero

    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.degrees(np.arccos(cosine)))
    return (
        angle,
        len(matches),
        inlier_ratio,
        np.asarray(rotation, dtype=np.float64),
        np.asarray(translation[:, 0], dtype=np.float64),
    )


def smooth(values: np.ndarray, radius: int = 2) -> np.ndarray:
    if radius <= 0 or len(values) < 3:
        return values
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / radius) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(values, radius, mode="edge"), kernel, mode="valid")


def turning_states(
    scores: np.ndarray,
    enter_threshold: float,
    exit_threshold: float,
    enter_frames: int = 2,
    exit_frames: int = 3,
    merge_gap: int = 3,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    intervals = []
    in_turn = False
    high_run = 0
    low_run = 0
    start = 0
    for frame, score in enumerate(scores):
        if not in_turn:
            high_run = high_run + 1 if score > enter_threshold else 0
            if high_run >= enter_frames:
                start = frame - high_run + 1
                in_turn = True
                low_run = 0
        else:
            low_run = low_run + 1 if score < exit_threshold else 0
            if low_run >= exit_frames:
                intervals.append((start, frame - low_run + 1))
                in_turn = False
                high_run = 0
                low_run = 0
    if in_turn:
        intervals.append((start, len(scores)))

    merged = []
    for start, end in intervals:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    states = np.full(len(scores), "linear", dtype="<U6")
    for start, end in merged:
        states[start:end] = "turn"
    return states, merged


def merge_short_linear_gaps(
    states: np.ndarray,
    centers: np.ndarray,
    max_distance: float,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int, float]]]:
    """Fill short LINEAR runs bounded by TURN on both sides."""
    merged_states = states.copy()
    cumulative_distance = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1)),
        )
    )
    filled_gaps = []
    run_start = 0
    while run_start < len(merged_states):
        run_end = run_start + 1
        while (
            run_end < len(merged_states)
            and merged_states[run_end] == merged_states[run_start]
        ):
            run_end += 1
        bounded_by_turn = (
            merged_states[run_start] == "linear"
            and run_start > 0
            and run_end < len(merged_states)
            and merged_states[run_start - 1] == "turn"
            and merged_states[run_end] == "turn"
        )
        if bounded_by_turn:
            gap_distance = float(
                cumulative_distance[run_end] - cumulative_distance[run_start - 1]
            )
            if gap_distance <= max_distance:
                merged_states[run_start:run_end] = "turn"
                filled_gaps.append((run_start, run_end, gap_distance))
        run_start = run_end

    turn_indices = np.flatnonzero(merged_states == "turn")
    intervals = []
    if len(turn_indices):
        interval_start = int(turn_indices[0])
        previous = interval_start
        for frame in turn_indices[1:]:
            frame = int(frame)
            if frame != previous + 1:
                intervals.append((interval_start, previous + 1))
                interval_start = frame
            previous = frame
        intervals.append((interval_start, previous + 1))
    return merged_states, intervals, filled_gaps


def chain_feature_trajectory(
    rotations: list[np.ndarray],
    translations: list[np.ndarray],
    gt_poses: np.ndarray,
) -> np.ndarray:
    centers = np.empty((len(rotations), 3), dtype=np.float64)
    centers[0] = gt_poses[0, :3, 3]
    world_from_camera = gt_poses[0, :3, :3].copy()
    gt_steps = np.linalg.norm(np.diff(gt_poses[:, :3, 3], axis=0), axis=1)
    step_scale = float(np.median(gt_steps[gt_steps > 1e-6]))
    for frame in range(1, len(rotations)):
        world_from_camera = world_from_camera @ rotations[frame].T
        translation = translations[frame]
        norm = np.linalg.norm(translation)
        if norm > 1e-12:
            centers[frame] = (
                centers[frame - 1]
                - step_scale * world_from_camera @ (translation / norm)
            )
        else:
            centers[frame] = centers[frame - 1]
    return centers


def find_trajectory_loop_candidates(
    centers: np.ndarray,
    radius: float,
    min_frame_gap: int,
    min_path_distance: float,
    nms_frames: int,
    max_pairs: int,
) -> list[tuple[int, int, float]]:
    """Find spatial revisits on a predicted trajectory without image retrieval."""
    cumulative_distance = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1)),
        )
    )
    candidates = []
    for current in range(min_frame_gap, len(centers)):
        previous_indices = np.arange(0, current - min_frame_gap + 1)
        traveled = cumulative_distance[current] - cumulative_distance[previous_indices]
        valid = traveled >= min_path_distance
        if not np.any(valid):
            continue
        valid_indices = previous_indices[valid]
        distances = np.linalg.norm(
            centers[valid_indices] - centers[current],
            axis=1,
        )
        best_position = int(np.argmin(distances))
        best_distance = float(distances[best_position])
        if best_distance <= radius:
            candidates.append(
                (current, int(valid_indices[best_position]), best_distance)
            )

    selected = []
    for current, previous, distance in sorted(candidates, key=lambda item: item[2]):
        suppressed = any(
            (
                abs(current - kept_current) <= nms_frames
                and abs(previous - kept_previous) <= nms_frames
            )
            or (
                abs(current - kept_previous) <= nms_frames
                and abs(previous - kept_current) <= nms_frames
            )
            for kept_current, kept_previous, _ in selected
        )
        if not suppressed:
            selected.append((current, previous, distance))
        if len(selected) >= max_pairs:
            break
    return selected


def save_profile(
    path: Path,
    states: np.ndarray,
    scores: np.ndarray,
    matches: np.ndarray,
    inlier_ratios: np.ndarray,
    poses: np.ndarray,
) -> None:
    cumulative_distance = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)),
        )
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "predicted_state",
                "distance_from_start_m",
                "predicted_rotation_degrees",
                "matches",
                "inlier_ratio",
                "gt_x",
                "gt_y",
                "gt_z",
            ]
        )
        for frame in range(len(poses)):
            writer.writerow(
                [
                    frame,
                    states[frame],
                    f"{cumulative_distance[frame]:.8g}",
                    f"{scores[frame]:.8g}",
                    int(matches[frame]),
                    f"{inlier_ratios[frame]:.8g}",
                    *[f"{value:.8g}" for value in poses[frame, :3, 3]],
                ]
            )


def save_plot(
    path: Path,
    sequence: str,
    poses: np.ndarray,
    feature_centers: np.ndarray,
    states: np.ndarray,
    scores: np.ndarray,
    intervals: list[tuple[int, int]],
    loop_pairs: list[tuple[int, int, float]],
    trajectory_loop_pairs: list[tuple[int, int, float]],
    loop_window: int,
    enter_threshold: float,
    exit_threshold: float,
) -> None:
    gt_xz = poses[:, [0, 2], 3]
    feature_xz = feature_centers[:, [0, 2]]
    gt_cumulative_distance = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)),
        )
    )
    feature_cumulative_distance = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(feature_centers, axis=0), axis=1)),
        )
    )
    fig = plt.figure(figsize=(18, 19))
    grid = fig.add_gridspec(3, 2, height_ratios=[0.8, 2.2, 2.2])
    score_ax = fig.add_subplot(grid[0, :])
    predict_ax = fig.add_subplot(grid[1, 0])
    gt_ax = fig.add_subplot(grid[1, 1])
    salad_loop_ax = fig.add_subplot(grid[2, 0])
    trajectory_loop_ax = fig.add_subplot(grid[2, 1])

    def draw_trajectory(axis, xy, cumulative_distance, panel_states, title):
        transition_frames = np.flatnonzero(panel_states[1:] != panel_states[:-1]) + 1
        annotation_frames = np.concatenate(([0], transition_frames))
        xy_min = np.min(xy, axis=0)
        xy_span = np.maximum(np.ptp(xy, axis=0), 1e-6)
        xy_normalized = (xy - xy_min) / xy_span
        trajectory_scale = max(xy_span)
        placed_label_centers = []
        axis.plot(
            xy[:, 0],
            xy[:, 1],
            color="#64748b",
            linewidth=1.2,
            label="Trajectory",
        )
        for state, color in (("linear", "#16a34a"), ("turn", "#f59e0b")):
            selected = panel_states == state
            axis.scatter(
                xy[selected, 0],
                xy[selected, 1],
                s=9,
                color=color,
                linewidths=0,
                label=f"{state.upper()} ({selected.sum()})",
                zorder=3,
            )
        axis.scatter(
            xy[0, 0],
            xy[0, 1],
            marker="*",
            s=130,
            color="#2563eb",
            label="Start",
            zorder=4,
        )
        axis.scatter(
            xy[-1, 0],
            xy[-1, 1],
            marker="X",
            s=75,
            color="#7c3aed",
            label="End",
            zorder=4,
        )
        for annotation_index, frame in enumerate(annotation_frames):
            state = panel_states[frame].upper()
            label = (
                f"START · f={frame} · 0.0 m"
                if frame == 0
                else f"{state} · f={frame} · {cumulative_distance[frame]:.1f} m"
            )
            color = "#2563eb" if frame == 0 else (
                "#d97706" if panel_states[frame] == "turn" else "#15803d"
            )
            previous_frame = max(0, frame - 3)
            next_frame = min(len(xy) - 1, frame + 3)
            tangent = xy[next_frame] - xy[previous_frame]
            tangent_norm = np.linalg.norm(tangent)
            if tangent_norm <= 1e-12:
                normal = np.array([0.0, 1.0], dtype=np.float64)
            else:
                normal = np.array([-tangent[1], tangent[0]]) / tangent_norm

            candidates = []
            preferred_side = 1.0 if annotation_index % 2 == 0 else -1.0
            for distance_ratio in (0.055, 0.08, 0.11, 0.14, 0.18):
                for side in (preferred_side, -preferred_side):
                    position = (
                        xy[frame]
                        + side * distance_ratio * trajectory_scale * normal
                    )
                    normalized = (position - xy_min) / xy_span
                    delta_to_path = np.abs(xy_normalized - normalized)
                    # Approximate the rendered label rectangle in axes-relative
                    # coordinates. A valid box must contain no trajectory point.
                    path_clear = not np.any(
                        (delta_to_path[:, 0] < 0.075)
                        & (delta_to_path[:, 1] < 0.024)
                    )
                    label_clear = all(
                        not (
                            abs(normalized[0] - previous[0]) < 0.15
                            and abs(normalized[1] - previous[1]) < 0.052
                        )
                        for previous in placed_label_centers
                    )
                    rectangular_clearance = np.min(
                        np.maximum(
                            delta_to_path[:, 0] / 0.075,
                            delta_to_path[:, 1] / 0.024,
                        )
                    )
                    candidates.append(
                        (
                            path_clear and label_clear,
                            distance_ratio,
                            rectangular_clearance,
                            position,
                            normalized,
                        )
                    )

            valid_candidates = [candidate for candidate in candidates if candidate[0]]
            if valid_candidates:
                chosen = min(valid_candidates, key=lambda candidate: candidate[1])
            else:
                chosen = max(candidates, key=lambda candidate: candidate[2])
            label_position = chosen[3]
            placed_label_centers.append(chosen[4])
            axis.annotate(
                label,
                xy=(xy[frame, 0], xy[frame, 1]),
                xytext=(label_position[0], label_position[1]),
                textcoords="data",
                ha="center",
                va="center",
                fontsize=5.8,
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": color,
                    "alpha": 0.88,
                    "linewidth": 0.6,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": color,
                    "linewidth": 0.55,
                    "alpha": 0.8,
                },
                zorder=5,
            )
        axis.set_title(title)
        axis.set_xlabel("World X (m)")
        axis.set_ylabel("World Z (m)")
        axis.axis("equal")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best", fontsize=7)

    draw_trajectory(
        predict_ax,
        feature_xz,
        feature_cumulative_distance,
        states,
        "Predicted status — Essential Matrix trajectory (display scale)",
    )
    draw_trajectory(
        gt_ax,
        gt_xz,
        gt_cumulative_distance,
        states,
        "Predicted status projected onto ground-truth trajectory",
    )
    fig.suptitle(f"KITTI sequence {sequence}: predicted vs ground-truth motion states")

    def draw_loop_candidates(axis, xy, pairs, title, pair_kind):
        axis.plot(
            xy[:, 0],
            xy[:, 1],
            color="#94a3b8",
            linewidth=1.1,
            label="Trajectory",
            zorder=1,
        )
        colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(pairs), 1)))
        for loop_index, ((frame_a, frame_b, score), color) in enumerate(
            zip(pairs, colors),
            start=1,
        ):
            if not (0 <= frame_a < len(xy) and 0 <= frame_b < len(xy)):
                continue
            gt_separation = float(
                np.linalg.norm(
                    poses[frame_a, :3, 3] - poses[frame_b, :3, 3]
                )
            )
            for center in (frame_a, frame_b):
                begin = max(0, center - loop_window)
                end = min(len(xy), center + loop_window)
                axis.plot(
                    xy[begin:end, 0],
                    xy[begin:end, 1],
                    color=color,
                    linewidth=5.0,
                    alpha=0.8,
                    solid_capstyle="round",
                    zorder=3,
                )
            score_text = (
                f"sim={score:.4f}"
                if pair_kind == "salad"
                else f"Pred Δ={score:.2f} m"
            )
            axis.plot(
                [xy[frame_a, 0], xy[frame_b, 0]],
                [xy[frame_a, 1], xy[frame_b, 1]],
                color=color,
                linestyle="--",
                linewidth=1.4,
                alpha=0.9,
                label=(
                    f"L{loop_index}: f{frame_a} ↔ f{frame_b}, "
                    f"{score_text}, GT Δ={gt_separation:.2f} m"
                ),
                zorder=2,
            )
            axis.scatter(
                xy[frame_a, 0],
                xy[frame_a, 1],
                marker="o",
                s=55,
                facecolors="white",
                edgecolors=color,
                linewidths=1.8,
                zorder=4,
            )
            axis.scatter(
                xy[frame_b, 0],
                xy[frame_b, 1],
                marker="s",
                s=48,
                facecolors="white",
                edgecolors=color,
                linewidths=1.8,
                zorder=4,
            )
        axis.set_title(title)
        axis.set_xlabel("World X (m)")
        axis.set_ylabel("World Z (m)")
        axis.axis("equal")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best", fontsize=7)

    draw_loop_candidates(
        salad_loop_ax,
        gt_xz,
        loop_pairs,
        f"SALAD loop candidates on GT (windows: ±{loop_window} frames)",
        "salad",
    )
    draw_loop_candidates(
        trajectory_loop_ax,
        feature_xz,
        trajectory_loop_pairs,
        f"Trajectory-based loop candidates on Predict (windows: ±{loop_window} frames)",
        "trajectory",
    )

    frames = np.arange(len(scores))
    score_ax.plot(
        frames,
        scores,
        color="#dc2626",
        linewidth=1.0,
        label="Image-predicted rotation",
    )
    score_ax.axhline(enter_threshold, color="#dc2626", linestyle="--", linewidth=1, label="Enter turn")
    score_ax.axhline(exit_threshold, color="#2563eb", linestyle=":", linewidth=1, label="Exit turn")
    for start, end in intervals:
        score_ax.axvspan(start, end, color="#f59e0b", alpha=0.22)
    score_ax.set_title("Image-based relative rotation and detected TURN intervals")
    score_ax.set_xlabel("Frame")
    score_ax.set_ylabel("Relative rotation (deg)")
    score_ax.grid(True, alpha=0.25)
    score_ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max_width", type=int, default=640)
    parser.add_argument("--enter_threshold", type=float, default=0.7)
    parser.add_argument("--exit_threshold", type=float, default=0.35)
    parser.add_argument(
        "--merge_linear_distance",
        type=float,
        default=5.0,
        help="Merge a LINEAR run enclosed by TURN when predicted travel is at most this many metres.",
    )
    parser.add_argument(
        "--loop_closures",
        type=Path,
        default=None,
        help="loop_closures.txt produced by the reconstruction loop detector.",
    )
    parser.add_argument(
        "--loop_window",
        type=int,
        default=10,
        help="Frames highlighted on each side of a detected loop endpoint.",
    )
    parser.add_argument("--trajectory_loop_radius", type=float, default=5.0)
    parser.add_argument("--trajectory_loop_min_frame_gap", type=int, default=100)
    parser.add_argument("--trajectory_loop_min_path_distance", type=float, default=30.0)
    parser.add_argument("--trajectory_loop_nms", type=int, default=25)
    parser.add_argument("--trajectory_loop_max_pairs", type=int, default=8)
    args = parser.parse_args()

    images = sorted((args.sequence_dir / "image_2").glob("*.png"))
    poses = read_poses(args.poses)
    loop_pairs = read_loop_closures(args.loop_closures)
    if len(images) != len(poses):
        raise ValueError(f"Image/pose count mismatch: {len(images)} vs {len(poses)}")

    intrinsic = read_calibration(args.sequence_dir / "calib.txt", "P2")
    previous_image, scale = read_gray(images[0], args.max_width)
    intrinsic[:2, :] *= scale
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    previous_features = sift.detectAndCompute(previous_image, None)

    scores = [0.0]
    matches = [0]
    inlier_ratios = [0.0]
    rotations = [np.eye(3, dtype=np.float64)]
    translations = [np.zeros(3, dtype=np.float64)]
    for frame, image_path in enumerate(images[1:], start=1):
        image, current_scale = read_gray(image_path, args.max_width)
        if not np.isclose(scale, current_scale):
            raise ValueError("Input image scales are inconsistent")
        current_features = sift.detectAndCompute(image, None)
        angle, count, ratio, rotation, translation = estimate_motion(
            sift, matcher, previous_features, current_features, intrinsic
        )
        scores.append(angle)
        matches.append(count)
        inlier_ratios.append(ratio)
        rotations.append(rotation)
        translations.append(translation)
        previous_features = current_features
        if frame % 100 == 0 or frame == len(images) - 1:
            print(f"[KITTI Motion] processed {frame + 1}/{len(images)} frames")

    predicted_scores = smooth(np.asarray(scores, dtype=np.float64))
    predicted_states, predicted_intervals = turning_states(
        predicted_scores, args.enter_threshold, args.exit_threshold
    )
    feature_centers = chain_feature_trajectory(rotations, translations, poses)
    predicted_states, predicted_intervals, filled_linear_gaps = merge_short_linear_gaps(
        predicted_states,
        feature_centers,
        args.merge_linear_distance,
    )
    trajectory_loop_pairs = find_trajectory_loop_candidates(
        feature_centers,
        radius=args.trajectory_loop_radius,
        min_frame_gap=args.trajectory_loop_min_frame_gap,
        min_path_distance=args.trajectory_loop_min_path_distance,
        nms_frames=args.trajectory_loop_nms,
        max_pairs=args.trajectory_loop_max_pairs,
    )
    output = args.output or args.sequence_dir / "motion.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_plot(
        output,
        args.sequence_dir.name,
        poses,
        feature_centers,
        predicted_states,
        predicted_scores,
        predicted_intervals,
        loop_pairs,
        trajectory_loop_pairs,
        args.loop_window,
        args.enter_threshold,
        args.exit_threshold,
    )
    profile = output.with_name("motion_profile.csv")
    save_profile(
        profile,
        predicted_states,
        predicted_scores,
        np.asarray(matches),
        np.asarray(inlier_ratios),
        poses,
    )
    print(
        f"[KITTI Motion] predicted: linear={(predicted_states == 'linear').sum()}, "
        f"turn={(predicted_states == 'turn').sum()}, intervals={predicted_intervals}"
    )
    print(
        f"[KITTI Motion] filled LINEAR gaps <= {args.merge_linear_distance:g} m: "
        f"{filled_linear_gaps}"
    )
    print(f"[KITTI Motion] loop pairs: {loop_pairs}")
    print(f"[KITTI Motion] trajectory loop pairs: {trajectory_loop_pairs}")
    print(f"[KITTI Motion] wrote {output}")
    print(f"[KITTI Motion] wrote {profile}")


if __name__ == "__main__":
    main()

