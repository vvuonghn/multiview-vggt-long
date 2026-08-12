#!/usr/bin/env python3
"""Visualize alternating KITTI chunks as offset Matplotlib trajectories."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from utils.chunking import build_bounded_turn_aware_windows

EVEN_COLOR = "#2563eb"
ODD_COLOR = "#ea580c"
GT_COLOR = "#64748b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot even/odd chunks on opposite sides of a KITTI GT trajectory"
    )
    parser.add_argument("--motion_csv", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--linear_size", type=int, default=40)
    parser.add_argument("--turn_size", type=int, default=50)
    parser.add_argument("--max_size", type=int, default=50)
    parser.add_argument("--min_overlap", type=int, default=15)
    parser.add_argument("--max_overlap", type=int, default=25)
    parser.add_argument("--turn_merge_gap", type=int, default=20)
    parser.add_argument("--offset_m", type=float, default=1.5)
    parser.add_argument("--zoom_frames", type=int, default=500)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_states(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty motion CSV: {path}")
    column = "state" if "state" in rows[0] else "predicted_state"
    states = []
    for row in rows:
        state = row[column].strip().lower()
        states.append("turn" if state == "turn" else "linear")
    return np.asarray(states)


def read_gt_xy(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    return rows[:, [0, 2], 3]


def state_intervals(states: np.ndarray, selected_state: str) -> list[tuple[int, int]]:
    selected = np.flatnonzero(states == selected_state)
    if len(selected) == 0:
        return []
    intervals = []
    start = int(selected[0])
    previous = start
    for frame in selected[1:]:
        frame = int(frame)
        if frame != previous + 1:
            intervals.append((start, previous + 1))
            start = frame
        previous = frame
    intervals.append((start, previous + 1))
    return intervals


def balanced_linear_fill(
    start: int,
    end: int,
    size: int,
    min_overlap: int,
    max_overlap: int,
) -> list[dict]:
    """Cover [start,end) while keeping adjacent linear overlaps bounded."""
    length = int(end) - int(start)
    if length <= 0:
        return []
    if length <= size:
        return [
            {
                "start": int(start),
                "end": int(end),
                "kind": "linear_fill",
                "turn_centers": [],
            }
        ]
    if length <= 2 * size - min_overlap:
        short_size = math.ceil((length + min_overlap) / 2)
        second_start = int(end) - short_size
        return [
            {
                "start": int(start),
                "end": int(start) + short_size,
                "kind": "linear_fill",
                "turn_centers": [],
            },
            {
                "start": second_start,
                "end": int(end),
                "kind": "linear_fill",
                "turn_centers": [],
            },
        ]

    total_advance = length - size
    min_stride = size - max_overlap
    max_stride = size - min_overlap
    step_count = None
    for candidate in range(1, total_advance + 1):
        if candidate * min_stride <= total_advance <= candidate * max_stride:
            step_count = candidate
            break
    if step_count is None:
        raise RuntimeError(
            f"Cannot tile [{start},{end}) with size={size} and "
            f"overlap={min_overlap}..{max_overlap}"
        )

    base_stride, remainder = divmod(total_advance, step_count)
    strides = [base_stride + (1 if index < remainder else 0) for index in range(step_count)]
    starts = [int(start)]
    for stride in strides:
        starts.append(starts[-1] + stride)
    return [
        {
            "start": window_start,
            "end": window_start + size,
            "kind": "linear_fill",
            "turn_centers": [],
        }
        for window_start in starts
    ]


def build_controlled_turn_windows(
    states: np.ndarray,
    linear_size: int,
    turn_size: int,
    max_size: int,
    min_overlap: int,
    max_overlap: int,
    turn_merge_gap: int,
) -> list[dict]:
    """Turn-first plan with both minimum and maximum overlap constraints."""
    frame_count = len(states)
    if frame_count == 0:
        return []
    if linear_size > max_size or turn_size > max_size:
        raise ValueError("linear_size and turn_size must not exceed max_size")
    if not 0 <= min_overlap <= max_overlap < min(linear_size, turn_size):
        raise ValueError("Expected 0 <= min_overlap <= max_overlap < window sizes")

    raw_turn_intervals = state_intervals(states, "turn")
    turn_regions: list[dict] = []
    for start, end in raw_turn_intervals:
        center = (start + end - 1) // 2
        if turn_regions and start - turn_regions[-1]["end"] <= turn_merge_gap:
            turn_regions[-1]["end"] = end
            turn_regions[-1]["turn_centers"].append(center)
        else:
            turn_regions.append(
                {"start": start, "end": end, "turn_centers": [center]}
            )

    turn_windows = []
    max_turn_start = max(0, frame_count - turn_size)
    min_turn_stride = turn_size - max_overlap
    max_turn_stride = turn_size - min_overlap
    for region in turn_regions:
        region_length = int(region["end"]) - int(region["start"])
        if region_length <= turn_size:
            span = turn_size
            starts = [
                min(
                    max((int(region["start"]) + int(region["end"]) - span) // 2, 0),
                    max_turn_start,
                )
            ]
        else:
            step_count = math.ceil((region_length - turn_size) / max_turn_stride)
            step_count = max(1, step_count)
            stride = max(
                min_turn_stride,
                math.ceil((region_length - turn_size) / step_count),
            )
            stride = min(stride, max_turn_stride)
            span = turn_size + step_count * stride
            block_start = (int(region["start"]) + int(region["end"]) - span) // 2
            block_start = min(max(block_start, 0), frame_count - span)
            starts = [block_start + index * stride for index in range(step_count + 1)]

        region_windows = [
            {
                "start": int(start),
                "end": int(start + min(turn_size, frame_count)),
                "kind": "turn_centered",
                "turn_centers": [],
            }
            for start in starts
        ]
        for center in region["turn_centers"]:
            owner = min(
                range(len(region_windows)),
                key=lambda index: abs(
                    center
                    - (
                        int(region_windows[index]["start"])
                        + int(region_windows[index]["end"])
                        - 1
                    )
                    / 2.0
                ),
            )
            region_windows[owner]["turn_centers"].append(int(center))
        turn_windows.extend(region_windows)

    if not turn_windows:
        windows = balanced_linear_fill(
            0, frame_count, linear_size, min_overlap, max_overlap
        )
    else:
        windows = balanced_linear_fill(
            0,
            turn_windows[0]["start"] + min_overlap,
            linear_size,
            min_overlap,
            max_overlap,
        )
        windows.append(turn_windows[0])
        for previous_turn, current_turn in zip(turn_windows, turn_windows[1:]):
            direct_overlap = previous_turn["end"] - current_turn["start"]
            if direct_overlap < min_overlap:
                windows.extend(
                    balanced_linear_fill(
                        previous_turn["end"] - min_overlap,
                        current_turn["start"] + min_overlap,
                        linear_size,
                        min_overlap,
                        max_overlap,
                    )
                )
            windows.append(current_turn)
        if turn_windows[-1]["end"] < frame_count:
            windows.extend(
                balanced_linear_fill(
                    turn_windows[-1]["end"] - min_overlap,
                    frame_count,
                    linear_size,
                    min_overlap,
                    max_overlap,
                )
            )

    for chunk_id, chunk in enumerate(windows):
        chunk["id"] = chunk_id
        chunk["size"] = int(chunk["end"]) - int(chunk["start"])
    for left, right in zip(windows, windows[1:]):
        overlap = int(left["end"]) - int(right["start"])
        if not min_overlap <= overlap <= max_overlap:
            raise RuntimeError(
                f"Chunk overlap {overlap} outside {min_overlap}..{max_overlap}: "
                f"{left} -> {right}"
            )
    if windows[0]["start"] != 0 or windows[-1]["end"] != frame_count:
        raise RuntimeError("Controlled chunk plan does not cover the sequence")
    for turn_start, turn_end in raw_turn_intervals:
        for frame in range(turn_start, turn_end):
            if not any(
                chunk["kind"] == "turn_centered"
                and int(chunk["start"]) <= frame < int(chunk["end"])
                for chunk in windows
            ):
                raise RuntimeError(f"TURN frame {frame} is not covered by a TURN chunk")
    return windows


def trajectory_normals(xy: np.ndarray) -> np.ndarray:
    tangents = np.empty_like(xy)
    tangents[0] = xy[1] - xy[0]
    tangents[-1] = xy[-1] - xy[-2]
    tangents[1:-1] = xy[2:] - xy[:-2]
    norms = np.linalg.norm(tangents, axis=1)
    valid = norms > 1e-9
    tangents[valid] /= norms[valid, None]
    tangents[~valid] = (1.0, 0.0)
    return np.column_stack((-tangents[:, 1], tangents[:, 0]))


def chunk_style(chunk_id: int) -> tuple[str, str, float]:
    if chunk_id % 2 == 0:
        return EVEN_COLOR, "-", 2.0
    return ODD_COLOR, "-", 2.0


def offset_chunk_points(
    xy: np.ndarray,
    normals: np.ndarray,
    chunk: dict,
    offset_m: float,
    clip_start: int | None = None,
    clip_end: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    start = int(chunk["start"])
    end = int(chunk["end"])
    if clip_start is not None:
        start = max(start, int(clip_start))
    if clip_end is not None:
        end = min(end, int(clip_end))
    indices = np.arange(start, end, dtype=np.int64)
    sign = 1.0 if int(chunk["id"]) % 2 == 0 else -1.0
    points = xy[indices] + sign * float(offset_m) * normals[indices]
    return indices, points


def draw_chunks(
    axis,
    xy: np.ndarray,
    normals: np.ndarray,
    chunks: list[dict],
    offset_m: float,
    frame_start: int,
    frame_end: int,
    annotate: bool,
) -> None:
    axis.plot(
        xy[frame_start:frame_end, 0],
        xy[frame_start:frame_end, 1],
        color=GT_COLOR,
        linewidth=1.0,
        alpha=0.65,
        zorder=1,
    )

    visible = []
    for chunk in chunks:
        if int(chunk["end"]) <= frame_start or int(chunk["start"]) >= frame_end:
            continue
        indices, points = offset_chunk_points(
            xy,
            normals,
            chunk,
            offset_m,
            frame_start,
            frame_end,
        )
        if len(points) == 0:
            continue
        color, linestyle, linewidth = chunk_style(int(chunk["id"]))
        axis.plot(
            points[:, 0],
            points[:, 1],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=3,
        )
        visible.append(chunk)

        if annotate:
            midpoint = int((max(int(chunk["start"]), frame_start) + min(int(chunk["end"]), frame_end) - 1) // 2)
            sign = 1.0 if int(chunk["id"]) % 2 == 0 else -1.0
            label_point = xy[midpoint] + sign * offset_m * normals[midpoint]
            kind = "T" if chunk["kind"] == "turn_centered" else "L"
            axis.annotate(
                f"C{chunk['id']} {kind}\n[{chunk['start']},{chunk['end']})",
                xy=label_point,
                xytext=(4, 4 if sign > 0 else -18),
                textcoords="offset points",
                fontsize=5.3,
                color=color,
                zorder=5,
            )

        for center in chunk.get("turn_centers", []):
            center = int(center)
            if frame_start <= center < frame_end:
                sign = 1.0 if int(chunk["id"]) % 2 == 0 else -1.0
                marker = xy[center] + sign * offset_m * normals[center]
                axis.scatter(
                    marker[0],
                    marker[1],
                    marker="D",
                    s=15 if annotate else 5,
                    color="#111827",
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=6,
                )

    if annotate:
        for previous, current in zip(chunks, chunks[1:]):
            overlap_start = int(current["start"])
            overlap_end = int(previous["end"])
            if overlap_end <= overlap_start:
                continue
            overlap_mid = (overlap_start + overlap_end - 1) // 2
            if not frame_start <= overlap_mid < frame_end:
                continue
            previous_sign = 1.0 if int(previous["id"]) % 2 == 0 else -1.0
            current_sign = 1.0 if int(current["id"]) % 2 == 0 else -1.0
            first = xy[overlap_mid] + previous_sign * offset_m * normals[overlap_mid]
            second = xy[overlap_mid] + current_sign * offset_m * normals[overlap_mid]
            axis.plot(
                [first[0], second[0]],
                [first[1], second[1]],
                color="#16a34a",
                linewidth=0.8,
                alpha=0.9,
                zorder=4,
            )
            label_point = 0.5 * (first + second)
            axis.annotate(
                f"overlap={overlap_end - overlap_start}",
                xy=label_point,
                xytext=(3, 2),
                textcoords="offset points",
                fontsize=4.8,
                color="#15803d",
                zorder=6,
            )

    axis.axis("equal")
    axis.grid(True, alpha=0.18)
    axis.tick_params(labelsize=6)


def legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=GT_COLOR, linewidth=1.2, label="Ground truth centerline"),
        Line2D([0], [0], color=EVEN_COLOR, linewidth=2.2, linestyle="-", label="Even chunk: left offset, blue"),
        Line2D([0], [0], color=ODD_COLOR, linewidth=2.2, linestyle="-", label="Odd chunk: right offset, orange"),
        Line2D([0], [0], color="#16a34a", linewidth=1.0, label="Overlap connector"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#111827", markersize=4, label="TURN center"),
    ]


def save_full_plot(
    path: Path,
    xy: np.ndarray,
    normals: np.ndarray,
    chunks: list[dict],
    offset_m: float,
    dpi: int,
) -> None:
    fig, axis = plt.subplots(figsize=(13, 10))
    draw_chunks(axis, xy, normals, chunks, offset_m, 0, len(xy), annotate=False)
    axis.set_title(
        f"Offset chunk overview | {len(chunks)} chunks | offset = +/-{offset_m:g} m"
    )
    axis.legend(handles=legend_handles(), loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_zoom_plot(
    path: Path,
    xy: np.ndarray,
    normals: np.ndarray,
    chunks: list[dict],
    offset_m: float,
    zoom_frames: int,
    dpi: int,
) -> None:
    panel_count = math.ceil(len(xy) / zoom_frames)
    columns = 3
    rows = math.ceil(panel_count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(18, 5.2 * rows), squeeze=False)
    for panel, axis in enumerate(axes.flat):
        start = panel * zoom_frames
        end = min(len(xy), start + zoom_frames)
        if start >= len(xy):
            axis.axis("off")
            continue
        draw_chunks(axis, xy, normals, chunks, offset_m, start, end, annotate=True)
        axis.set_title(f"Frames [{start}, {end})", fontsize=9)
    fig.legend(handles=legend_handles(), loc="upper center", ncols=5, fontsize=8)
    fig.suptitle(
        "Chunk overlap detail: alternating left/right offsets prevent occlusion",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.982))
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_plan(path: Path, chunks: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["chunk_id", "kind", "start", "end_exclusive", "frames", "turn_centers", "overlap_with_previous"]
        )
        for index, chunk in enumerate(chunks):
            overlap = 0 if index == 0 else int(chunks[index - 1]["end"]) - int(chunk["start"])
            writer.writerow(
                [
                    chunk["id"],
                    chunk["kind"],
                    chunk["start"],
                    chunk["end"],
                    chunk["size"],
                    "|".join(str(value) for value in chunk.get("turn_centers", [])),
                    overlap,
                ]
            )


def main() -> None:
    args = parse_args()
    states = read_states(args.motion_csv.expanduser().resolve())
    xy = read_gt_xy(args.poses.expanduser().resolve())
    if len(states) != len(xy):
        raise ValueError(f"State/pose length mismatch: {len(states)} vs {len(xy)}")
    chunks = build_bounded_turn_aware_windows(
        states,
        linear_size=int(args.linear_size),
        turn_size=int(args.turn_size),
        max_size=int(args.max_size),
        min_overlap=int(args.min_overlap),
        max_overlap=int(args.max_overlap),
        turn_merge_gap=max(0, int(args.turn_merge_gap)),
    )
    normals = trajectory_normals(xy)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    zoom_path = output.with_name(f"{output.stem}_zoom.png")
    plan_path = output.with_name(f"{output.stem}_plan.csv")
    save_full_plot(output, xy, normals, chunks, args.offset_m, args.dpi)
    save_zoom_plot(
        zoom_path,
        xy,
        normals,
        chunks,
        args.offset_m,
        max(50, int(args.zoom_frames)),
        args.dpi,
    )
    save_plan(plan_path, chunks)
    overlaps = [
        int(left["end"]) - int(right["start"])
        for left, right in zip(chunks, chunks[1:])
    ]
    print(
        f"[ChunkOffset] chunks={len(chunks)} "
        f"overlap={min(overlaps) if overlaps else 0}..{max(overlaps) if overlaps else 0}"
    )
    print(f"[ChunkOffset] wrote {output}")
    print(f"[ChunkOffset] wrote {zoom_path}")
    print(f"[ChunkOffset] wrote {plan_path}")


if __name__ == "__main__":
    main()
