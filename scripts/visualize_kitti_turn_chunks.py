#!/usr/bin/env python3
"""Build and visualize a turn-aware KITTI reconstruction chunk plan."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from loop_utils.config_utils import load_config
from utils.chunking import (
    build_bounded_turn_aware_windows,
    save_chunk_plan as save_canonical_chunk_plan,
    state_intervals,
)
from utils.motion import (
    estimate_sequence_motion,
    get_config_from_mapping as get_image_motion_config,
    save_csv as save_image_motion_csv,
)
from scripts.visualize_kitti_chunk_offsets import (
    save_full_plot as save_offset_chunk_plot,
    save_zoom_plot as save_offset_chunk_zoom_plot,
    trajectory_normals,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_poses(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4, dtype=np.float64), (len(rows), 1, 1))
    poses[:, :3, :4] = rows
    return poses


def read_states(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    state_column = "state" if "state" in rows[0] else "predicted_state"
    return np.asarray([row[state_column] for row in rows], dtype="<U8")


def estimate_and_save_motion_profile(
    sequence_dir: Path,
    config_path: Path,
    output_dir: Path,
    camera_override: str | None,
):
    config = load_config(str(config_path))
    motion_cfg = dict(config.get("Model", {}).get("motion_aware", {}))
    camera = camera_override or motion_cfg.get("camera") or "image_2"
    camera_dir = sequence_dir / camera
    if not camera_dir.is_dir():
        raise FileNotFoundError(f"Motion camera directory not found: {camera_dir}")

    image_paths = sorted(
        path
        for path in camera_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No motion images found in {camera_dir}")
    print(
        f"[KITTI Chunk] estimating image-only motion from {camera} "
        f"({len(image_paths)} timestamps)"
    )
    profile = estimate_sequence_motion(
        image_paths,
        get_image_motion_config(motion_cfg),
    )
    profile_path = output_dir / "motion_profile.csv"
    save_image_motion_csv(
        profile_path,
        profile.pair_motions,
        profile.states,
        profile.centers,
        profile.visual_steps,
        profile.interior_angles,
        profile.stop_spreads,
        profile.stop_path_lengths,
    )
    print(f"[KITTI Chunk] wrote {profile_path}")
    return profile


def save_plan(path: Path, chunks: list[dict]) -> None:
    save_canonical_chunk_plan(path, chunks)


def print_debug_plan(states: np.ndarray, chunks: list[dict], turn_size: int) -> None:
    turn_intervals = state_intervals(states, "turn")
    print(
        f"[KITTI Chunk Debug] states: linear={int(np.sum(states == 'linear'))} "
        f"turn={int(np.sum(states == 'turn'))} total={len(states)}"
    )
    print("[KITTI Chunk Debug] TURN intervals:")
    half_turn_size = int(turn_size) // 2
    for turn_id, (start, end) in enumerate(turn_intervals):
        center = (start + end - 1) // 2
        nominal_start = center - half_turn_size
        print(
            f"  T{turn_id}: range=[{start},{end}) size={end - start} "
            f"center={center} nominal_centered_window="
            f"[{nominal_start},{nominal_start + int(turn_size)})"
        )

    print("[KITTI Chunk Debug] planned chunks:")
    for chunk in chunks:
        centers = chunk["turn_centers"] or "-"
        print(
            f"  C{chunk['id']}: range=[{chunk['start']},{chunk['end']}) "
            f"size={chunk['size']} kind={chunk['kind']} "
            f"turn_centers={centers}"
        )

    print("[KITTI Chunk Debug] adjacent overlaps:")
    for previous, current in zip(chunks, chunks[1:]):
        overlap_start = current["start"]
        overlap_end = previous["end"]
        print(
            f"  C{previous['id']}->C{current['id']}: "
            f"range=[{overlap_start},{overlap_end}) "
            f"size={overlap_end - overlap_start}"
        )


def _trajectory_arc_length(poses: np.ndarray, first: int, second: int) -> float:
    """Path length actually traveled along GT between two frame indices (not the straight-line gap)."""
    lo, hi = (first, second) if first <= second else (second, first)
    if hi <= lo:
        return 0.0
    xyz = poses[lo:hi + 1, :3, 3]
    return float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))


def _local_average_speed(poses: np.ndarray, index: int, window_frames: int, frame_rate_hz: float) -> float:
    """Average GT speed (m/s) in a small window around a frame, used as a stationary-vehicle proxy."""
    lo = max(0, index - window_frames)
    hi = min(len(poses) - 1, index + window_frames)
    if hi <= lo:
        return 0.0
    xyz = poses[lo:hi + 1, :3, 3]
    path = float(np.sum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))
    return path / ((hi - lo) / max(frame_rate_hz, 1e-9))


def filter_loop_closures_by_motion(
    loop_closures: list[tuple[int, int, float]],
    poses: np.ndarray,
    min_travel_distance_m: float,
    stationary_window_frames: int,
    stationary_speed_mps: float,
    frame_rate_hz: float,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float, str]]]:
    """Reject loop candidates caused by a parked vehicle or by frames that never traveled far apart.

    A real loop closure requires the vehicle to have driven away and come back; it is not just two
    frames that happen to look alike because the car was standing still, or because they are close
    together along the route even though their frame indices differ.
    """
    kept: list[tuple[int, int, float]] = []
    rejected: list[tuple[int, int, float, str]] = []
    for first, second, score in loop_closures:
        if first >= len(poses) or second >= len(poses):
            kept.append((first, second, score))
            continue
        travel = _trajectory_arc_length(poses, first, second)
        speed_first = _local_average_speed(poses, first, stationary_window_frames, frame_rate_hz)
        speed_second = _local_average_speed(poses, second, stationary_window_frames, frame_rate_hz)
        reasons = []
        if speed_first < stationary_speed_mps:
            reasons.append(f"frame {first} stationary ({speed_first:.3f} m/s)")
        if speed_second < stationary_speed_mps:
            reasons.append(f"frame {second} stationary ({speed_second:.3f} m/s)")
        if travel < min_travel_distance_m:
            reasons.append(f"traveled {travel:.2f}m < {min_travel_distance_m:.2f}m")
        if reasons:
            rejected.append((first, second, score, "; ".join(reasons)))
        else:
            kept.append((first, second, score))
    return kept, rejected


def save_loop_debug_plot(path: Path, loop_closures: list[tuple[int, int, float]], frame_count: int) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 6.5))
    if loop_closures:
        current = np.asarray([pair[0] for pair in loop_closures], dtype=np.int64)
        matched = np.asarray([pair[1] for pair in loop_closures], dtype=np.int64)
        similarity = np.asarray([pair[2] for pair in loop_closures], dtype=np.float64)
        points = axis.scatter(
            current,
            matched,
            c=similarity,
            cmap="viridis",
            vmin=min(0.8, float(similarity.min())),
            vmax=1.0,
            s=55,
            edgecolors="white",
            linewidths=0.6,
        )
        fig.colorbar(points, ax=axis, label="Descriptor similarity")
        for first, second, score in loop_closures:
            axis.annotate(
                f"({first},{second}) {score:.3f}",
                (first, second),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )
    else:
        axis.text(
            0.5,
            0.5,
            "No loop closures detected",
            transform=axis.transAxes,
            ha="center",
            va="center",
        )
    axis.plot((0, frame_count - 1), (0, frame_count - 1), "--", color="#94a3b8", linewidth=1)
    axis.set_xlim(0, max(frame_count - 1, 1))
    axis.set_ylim(0, max(frame_count - 1, 1))
    axis.set_xlabel("Current frame")
    axis.set_ylabel("Matched earlier frame")
    axis.set_title("Loop-closure candidates (SALAD)")
    axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_loop_trajectory_plot(
    path: Path,
    poses: np.ndarray,
    loop_closures: list[tuple[int, int, float]],
    radius: int = 5,
) -> None:
    """Plot loop-pair neighborhoods on the ground-truth X-Z trajectory."""
    xy = poses[:, [0, 2], 3]
    fig, axis = plt.subplots(figsize=(10, 8.5))
    axis.plot(
        xy[:, 0],
        xy[:, 1],
        color="#334155",
        linewidth=3.0,
        label="Ground truth trajectory",
        zorder=1,
    )

    colors = plt.get_cmap("tab10")
    for loop_id, (first, second, score) in enumerate(loop_closures):
        if first >= len(xy) or second >= len(xy):
            print(
                f"[KITTI Frontend] skip loop ({first},{second}): "
                f"GT contains {len(xy)} poses"
            )
            continue
        color = colors(loop_id % 10)
        label = f"L{loop_id}: {first}<->{second} ({score:.3f})"
        for center in (first, second):
            start = max(0, center - radius)
            end = min(len(xy), center + radius + 1)
            axis.plot(
                xy[start:end, 0],
                xy[start:end, 1],
                color=color,
                linewidth=4.0,
                solid_capstyle="round",
                zorder=3,
            )
        axis.plot(
            xy[[first, second], 0],
            xy[[first, second], 1],
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            label=label,
            zorder=2,
        )

    if not loop_closures:
        axis.text(
            0.5,
            0.5,
            "No loop closures detected",
            transform=axis.transAxes,
            ha="center",
            va="center",
        )
    axis.set_title(f"Loop closures on ground-truth trajectory (neighborhood = +/-{radius} frames)")
    axis.axis("equal")
    axis.grid(True, alpha=0.25)
    if loop_closures:
        axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_loop_debug(
    sequence_dir: Path,
    config: dict,
    output_dir: Path,
    camera_override: str | None,
    poses: np.ndarray | None = None,
    loop_radius: int = 5,
    min_loop_travel_m: float = 10.0,
    stationary_window_frames: int = 5,
    stationary_speed_mps: float = 0.5,
    frame_rate_hz: float = 10.0,
) -> list[tuple[int, int, float]]:
    if bool(config.get("Model", {}).get("useDBoW", False)):
        raise ValueError("Frontend debug currently supports the configured SALAD loop detector only")
    camera = (
        camera_override
        or config.get("Model", {}).get("loop_camera")
        or config.get("Model", {}).get("motion_aware", {}).get("camera")
        or "image_2"
    )
    image_dir = sequence_dir / camera
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Loop camera directory not found: {image_dir}")

    from LoopModels.LoopModel import LoopDetector

    loop_path = output_dir / "loop_closures.txt"
    print(f"[KITTI Frontend] detecting loops from {image_dir}")
    detector = LoopDetector(
        image_dir=str(image_dir),
        output=str(loop_path),
        config=config,
    )
    loop_closures = detector.run() or []
    frame_count = len(detector.image_paths or [])

    if poses is not None and loop_closures:
        kept, rejected = filter_loop_closures_by_motion(
            loop_closures,
            poses,
            min_travel_distance_m=min_loop_travel_m,
            stationary_window_frames=stationary_window_frames,
            stationary_speed_mps=stationary_speed_mps,
            frame_rate_hz=frame_rate_hz,
        )
        print(
            f"[KITTI Frontend] motion filter: kept {len(kept)}/{len(loop_closures)} loop "
            f"pairs (min_travel={min_loop_travel_m:.1f}m, stationary_speed={stationary_speed_mps:.2f}m/s)"
        )
        if rejected:
            rejected_path = output_dir / "loop_closures_rejected.txt"
            with rejected_path.open("w", encoding="utf-8") as handle:
                handle.write("# Loop candidates rejected by GT motion filter (index1, index2, similarity, reason)\n")
                for first, second, score, reason in rejected:
                    handle.write(f"{first}, {second}, {score:.4f}, {reason}\n")
                    print(f"[KITTI Frontend] rejected loop ({first},{second}) sim={score:.3f}: {reason}")
            print(f"[KITTI Frontend] wrote {rejected_path}")
        loop_closures = kept
        with loop_path.open("w", encoding="utf-8") as handle:
            handle.write("# Loop Detection Results after GT motion filter (index1, index2, similarity)\n")
            handle.write("\n# Loop pairs:\n")
            for first, second, score in loop_closures:
                handle.write(f"{first}, {second}, {score:.4f}\n")

    matrix_plot_path = output_dir / "loop_closures_matrix.png"
    save_loop_debug_plot(matrix_plot_path, loop_closures, frame_count)
    print(f"[KITTI Frontend] wrote {matrix_plot_path}")
    if poses is not None:
        loop_plot_path = output_dir / "loop_closures.png"
        save_loop_trajectory_plot(loop_plot_path, poses, loop_closures, radius=loop_radius)
        print(f"[KITTI Frontend] wrote {loop_plot_path}")
    return loop_closures


def save_plot(
    path: Path,
    sequence: str,
    poses: np.ndarray,
    states: np.ndarray,
    chunks: list[dict],
    max_size: int,
    offset_m: float = 1.5,
    zoom_frames: int = 500,
    dpi: int = 300,
) -> None:
    xy = poses[:, [0, 2], 3]
    if len(xy) != len(states):
        raise ValueError(f"Pose/state count mismatch: {len(xy)} vs {len(states)}")
    normals = trajectory_normals(xy)
    save_offset_chunk_plot(path, xy, normals, chunks, float(offset_m), int(dpi))
    zoom_path = path.with_name(f"{path.stem}_zoom.png")
    save_offset_chunk_zoom_plot(
        zoom_path,
        xy,
        normals,
        chunks,
        float(offset_m),
        max(50, int(zoom_frames)),
        int(dpi),
    )
    print(
        f"[KITTI Chunk] offset view: GT=center, even=left, odd=right, "
        f"offset=+/-{float(offset_m):g}m"
    )
    print(f"[KITTI Chunk] wrote {zoom_path}")


def save_timeline_plot(
    path: Path,
    sequence: str,
    states: np.ndarray,
    chunks: list[dict],
    max_size: int,
) -> None:
    fig, (motion_axis, chunk_axis) = plt.subplots(2, 1, figsize=(15, 5.2), sharex=True)
    for state, color, label in (
        ("linear", "#16a34a", "LINEAR"),
        ("turn", "#f59e0b", "TURN"),
    ):
        for interval_index, (start, end) in enumerate(state_intervals(states, state)):
            motion_axis.axvspan(
                start,
                end,
                color=color,
                alpha=0.9,
                label=label if interval_index == 0 else None,
            )
    for start, end in state_intervals(states, "turn"):
        center = (start + end - 1) // 2
        motion_axis.scatter(center, 0.5, marker="D", s=28, color="#2563eb", zorder=4)
    motion_axis.set_ylim(0, 1)
    motion_axis.set_yticks([])
    motion_axis.set_title("Image-only motion states")
    motion_axis.legend(loc="upper right", ncols=2, fontsize=8)

    coverage_count = np.zeros(len(states), dtype=np.int32)
    sole_owner = np.full(len(states), -1, dtype=np.int32)
    for chunk in chunks:
        selected = slice(chunk["start"], chunk["end"])
        coverage_count[selected] += 1
        sole_owner[selected] = chunk["id"]
    style_colors = {"even": "#2563eb", "odd": "#dc2626", "overlap": "#16a34a"}
    edge_styles = [
        "overlap"
        if coverage_count[frame] > 1
        else "even"
        if sole_owner[frame] % 2 == 0
        else "odd"
        for frame in range(len(states) - 1)
    ]
    run_start = 0
    shown = set()
    labels = {"even": "Even chunk", "odd": "Odd chunk", "overlap": "Overlap"}
    for edge_index in range(1, len(edge_styles) + 1):
        if edge_index < len(edge_styles) and edge_styles[edge_index] == edge_styles[run_start]:
            continue
        style = edge_styles[run_start]
        chunk_axis.plot(
            (run_start, edge_index + 1),
            (0, 0),
            color=style_colors[style],
            linewidth=12,
            solid_capstyle="butt",
            label=labels[style] if style not in shown else None,
        )
        shown.add(style)
        run_start = edge_index
    for chunk in chunks:
        chunk_axis.axvline(chunk["start"], color="#64748b", linewidth=0.35, alpha=0.55)
    for start, end in state_intervals(states, "turn"):
        center = (start + end - 1) // 2
        chunk_axis.scatter(center, 0, marker="D", s=28, color="#2563eb", zorder=4)
    chunk_axis.set_ylim(-0.6, 0.6)
    chunk_axis.set_yticks([])
    chunk_axis.set_xlim(0, max(len(states) - 1, 1))
    chunk_axis.set_xlabel("Timestep")
    chunk_axis.set_title(f"Bounded chunks · max={max_size} timestamps")
    chunk_axis.legend(loc="upper right", ncols=3, fontsize=8)
    chunk_axis.grid(True, axis="x", alpha=0.25)

    fig.suptitle(f"Sequence {sequence}: GT-free frontend debug")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", type=Path, required=True)
    parser.add_argument(
        "--poses",
        type=Path,
        default=None,
        help="Optional GT/pose trajectory used only for spatial visualization.",
    )
    parser.add_argument("--motion_profile", type=Path, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "multiview-kitti-turn.yaml",
    )
    parser.add_argument("--camera", default=None)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print LINEAR/TURN intervals, planned chunks, and pairwise overlaps.",
    )
    parser.add_argument(
        "--detect_loop",
        action="store_true",
        help="Run SALAD loop detection and save loop_closures.txt/png before reconstruction.",
    )
    parser.add_argument(
        "--loop_radius",
        type=int,
        default=5,
        help="Frames shown on each side of a detected loop frame in the GT plot.",
    )
    parser.add_argument(
        "--min_loop_travel_m",
        type=float,
        default=10.0,
        help="Reject loop candidates whose GT-traveled path between the two frames is below this "
        "many meters (requires --poses). Guards against nearby-in-route false positives.",
    )
    parser.add_argument(
        "--stationary_window_frames",
        type=int,
        default=5,
        help="Half-window (in frames) used to estimate local vehicle speed around each loop frame "
        "(requires --poses).",
    )
    parser.add_argument(
        "--stationary_speed_mps",
        type=float,
        default=0.5,
        help="Reject a loop candidate if either endpoint's local GT speed is below this (m/s), "
        "treated as the vehicle standing still (requires --poses).",
    )
    parser.add_argument(
        "--frame_rate_hz",
        type=float,
        default=10.0,
        help="Camera frame rate used to convert GT displacement to speed (KITTI raw is ~10Hz).",
    )
    parser.add_argument("--linear_size", type=int, default=None)
    parser.add_argument("--turn_size", type=int, default=None)
    parser.add_argument("--max_size", type=int, default=None)
    parser.add_argument("--min_overlap", type=int, default=None)
    parser.add_argument("--max_overlap", type=int, default=None)
    parser.add_argument("--turn_merge_gap", type=int, default=None)
    parser.add_argument(
        "--chunk_offset_m",
        type=float,
        default=1.5,
        help="Left/right distance from the GT centerline used to separate chunks.",
    )
    parser.add_argument(
        "--chunk_zoom_frames",
        type=int,
        default=500,
        help="Frames per annotated panel in the additional chunk_zoom.png.",
    )
    parser.add_argument("--chunk_dpi", type=int, default=300)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output PNG path. Use the current run directory under exps/.",
    )
    args = parser.parse_args()

    output = args.output
    resolved_output = output.expanduser().resolve()
    resolved_sequence_dir = args.sequence_dir.expanduser().resolve()
    repo_data_dir = (REPO_ROOT / "data").resolve()
    if (
        resolved_sequence_dir == resolved_output.parent
        or resolved_sequence_dir in resolved_output.parents
        or repo_data_dir in resolved_output.parents
    ):
        raise ValueError(
            f"Refusing to write visualization into source data: {resolved_output}. "
            "Choose an output path under exps/."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    config = load_config(str(args.config))
    motion_cfg = config.get("Model", {}).get("motion_aware", {})
    linear_size = int(
        args.linear_size
        if args.linear_size is not None
        else motion_cfg.get("linear_window_timesteps", 40)
    )
    turn_size = int(
        args.turn_size
        if args.turn_size is not None
        else motion_cfg.get("turn_window_timesteps", 50)
    )
    max_size = int(
        args.max_size
        if args.max_size is not None
        else motion_cfg.get("max_window_timesteps", 50)
    )
    min_overlap = int(
        args.min_overlap
        if args.min_overlap is not None
        else motion_cfg.get("min_overlap_timesteps", 15)
    )
    max_overlap = int(
        args.max_overlap
        if args.max_overlap is not None
        else motion_cfg.get("max_overlap_timesteps", 25)
    )
    turn_merge_gap = int(
        args.turn_merge_gap
        if args.turn_merge_gap is not None
        else motion_cfg.get("turn_merge_gap_timesteps", 20)
    )
    poses = read_poses(args.poses) if args.poses is not None else None
    if args.motion_profile is not None:
        print(f"[KITTI Chunk] reading motion profile: {args.motion_profile}")
        states = read_states(args.motion_profile)
    else:
        profile = estimate_and_save_motion_profile(
            args.sequence_dir,
            args.config,
            output.parent,
            args.camera,
        )
        states = profile.states
    if poses is not None and len(poses) != len(states):
        raise ValueError(f"Pose/state count mismatch: {len(poses)} vs {len(states)}")
    chunks = build_bounded_turn_aware_windows(
        states,
        linear_size=linear_size,
        turn_size=turn_size,
        max_size=max_size,
        min_overlap=min_overlap,
        max_overlap=max_overlap,
        turn_merge_gap=turn_merge_gap,
    )
    if args.debug:
        print_debug_plan(states, chunks, turn_size)
    if poses is None:
        save_timeline_plot(output, args.sequence_dir.name, states, chunks, max_size)
    else:
        save_plot(
            output,
            args.sequence_dir.name,
            poses,
            states,
            chunks,
            max_size,
            offset_m=args.chunk_offset_m,
            zoom_frames=args.chunk_zoom_frames,
            dpi=args.chunk_dpi,
        )
    plan = output.with_name("chunk_plan.csv")
    save_plan(plan, chunks)
    print(f"[KITTI Chunk] {len(chunks)} chunks")
    print(
        "[KITTI Chunk] sizes: "
        + ", ".join(f"C{chunk['id']}={chunk['size']}" for chunk in chunks)
    )
    print(f"[KITTI Chunk] wrote {output}")
    print(f"[KITTI Chunk] wrote {plan}")
    if args.detect_loop:
        loop_closures = run_loop_debug(
            args.sequence_dir,
            config,
            output.parent,
            args.camera,
            poses,
            max(0, args.loop_radius),
            min_loop_travel_m=args.min_loop_travel_m,
            stationary_window_frames=max(1, args.stationary_window_frames),
            stationary_speed_mps=args.stationary_speed_mps,
            frame_rate_hz=args.frame_rate_hz,
        )
        print(f"[KITTI Frontend] loop closures: {len(loop_closures)}")


if __name__ == "__main__":
    main()
