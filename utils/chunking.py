#!/usr/bin/env python3
"""Turn-aware chunk planning from a saved image-motion profile.

This module is the public home of chunk planning.  It deliberately consumes a
CSV artifact instead of estimating motion so loop filtering and reconstruction
can use exactly the same STOP/STRAIGHT/TURN decisions.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# Keep low-level planning mechanics separate from artifact I/O. Production
# callers use this public module; ``chunking_core`` contains no pipeline I/O.
from utils.chunking_core import (
    build_bounded_turn_aware_windows,
    state_intervals,
)


def load_motion_states(path: str | Path) -> np.ndarray:
    """Read ordered states from either supported motion CSV schema."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Motion profile not found: {source}")

    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        state_column = next(
            (name for name in ("state", "predicted_state") if name in fieldnames),
            None,
        )
        frame_column = next(
            (name for name in ("frame", "timestamp", "index") if name in fieldnames),
            None,
        )
        if state_column is None:
            raise ValueError(
                f"{source} must contain a 'state' or 'predicted_state' column"
            )

        indexed_states: dict[int, str] = {}
        for row_number, row in enumerate(reader):
            frame = row_number if frame_column is None else int(row[frame_column])
            if frame < 0 or frame in indexed_states:
                raise ValueError(f"Invalid or duplicate frame {frame} in {source}")
            state = row[state_column].strip().lower()
            if state == "linear":
                state = "straight"
            if state not in {"stop", "straight", "turn"}:
                raise ValueError(f"Unsupported motion state {state!r} at frame {frame}")
            indexed_states[frame] = state

    if not indexed_states:
        raise ValueError(f"Motion profile is empty: {source}")
    expected = list(range(len(indexed_states)))
    if sorted(indexed_states) != expected:
        raise ValueError(f"Motion frames in {source} must be contiguous from zero")
    return np.asarray([indexed_states[index] for index in expected], dtype="<U8")


def validate_chunk_plan(chunks: list[dict], frame_count: int) -> None:
    """Validate coverage, ordering and adjacent overlap of a saved plan."""
    if not chunks:
        raise ValueError("Chunk plan is empty")
    if chunks[0]["start"] != 0 or chunks[-1]["end"] != frame_count:
        raise ValueError(
            f"Chunk plan must cover [0,{frame_count}); got "
            f"[{chunks[0]['start']},{chunks[-1]['end']})"
        )
    covered = np.zeros(frame_count, dtype=bool)
    previous_start = -1
    for expected_id, chunk in enumerate(chunks):
        if chunk["id"] != expected_id:
            raise ValueError(f"Expected chunk id {expected_id}, got {chunk['id']}")
        start, end = int(chunk["start"]), int(chunk["end"])
        if not 0 <= start < end <= frame_count:
            raise ValueError(f"Chunk {expected_id} has invalid range [{start},{end})")
        if start <= previous_start:
            raise ValueError("Chunk starts must be strictly increasing")
        previous_start = start
        covered[start:end] = True
    if not np.all(covered):
        missing = np.flatnonzero(~covered)
        raise ValueError(f"Chunk plan drops frames; first missing frame is {missing[0]}")


def save_chunk_plan(path: str | Path, chunks: list[dict]) -> None:
    """Write the canonical, timestep-based chunk plan."""
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["chunk_id", "start", "end_exclusive", "timesteps", "kind", "turn_centers"]
        )
        for chunk in chunks:
            writer.writerow(
                [
                    chunk["id"],
                    chunk["start"],
                    chunk["end"],
                    chunk["end"] - chunk["start"],
                    chunk.get("kind", "linear_fill"),
                    "|".join(str(value) for value in chunk.get("turn_centers", [])),
                ]
            )


def load_chunk_plan(path: str | Path, frame_count: int) -> list[dict]:
    """Load the canonical plan or the older runner plan schema."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Chunk plan not found: {source}")
    chunks: list[dict] = []
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        start_column = "start" if "start" in fields else "core_start"
        end_column = "end_exclusive" if "end_exclusive" in fields else "core_end_exclusive"
        if not {"chunk_id", start_column, end_column}.issubset(fields):
            raise ValueError(f"Unsupported chunk-plan schema in {source}")
        for row in reader:
            centers = row.get("turn_centers", "").strip()
            start, end = int(row[start_column]), int(row[end_column])
            chunks.append(
                {
                    "id": int(row["chunk_id"]),
                    "start": start,
                    "end": end,
                    "size": end - start,
                    "kind": row.get("kind", "linear_fill").strip() or "linear_fill",
                    "turn_centers": [int(value) for value in centers.split("|") if value],
                }
            )
    validate_chunk_plan(chunks, int(frame_count))
    return chunks


def plan_from_motion_profile(
    motion_profile: str | Path,
    *,
    linear_size: int = 40,
    turn_size: int = 50,
    max_size: int = 50,
    min_overlap: int = 15,
    max_overlap: int = 25,
    turn_merge_gap: int = 20,
) -> tuple[np.ndarray, list[dict]]:
    states = load_motion_states(motion_profile)
    chunks = build_bounded_turn_aware_windows(
        states,
        linear_size=linear_size,
        turn_size=turn_size,
        max_size=max_size,
        min_overlap=min_overlap,
        max_overlap=max_overlap,
        turn_merge_gap=turn_merge_gap,
    )
    validate_chunk_plan(chunks, len(states))
    return states, chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create chunks from an existing motion CSV")
    parser.add_argument("--motion_profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--linear_size", type=int, default=40)
    parser.add_argument("--turn_size", type=int, default=50)
    parser.add_argument("--max_size", type=int, default=50)
    parser.add_argument("--min_overlap", type=int, default=15)
    parser.add_argument("--max_overlap", type=int, default=25)
    parser.add_argument("--turn_merge_gap", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    states, chunks = plan_from_motion_profile(
        args.motion_profile,
        linear_size=args.linear_size,
        turn_size=args.turn_size,
        max_size=args.max_size,
        min_overlap=args.min_overlap,
        max_overlap=args.max_overlap,
        turn_merge_gap=args.turn_merge_gap,
    )
    save_chunk_plan(args.output, chunks)
    print(f"[Chunking] frames={len(states)} chunks={len(chunks)}")
    print(f"[Chunking] wrote {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
