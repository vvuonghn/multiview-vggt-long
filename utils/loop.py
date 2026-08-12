#!/usr/bin/env python3
"""SALAD loop detection with an image-motion STOP filter.

The SALAD detector proposes visually similar image pairs. This module keeps
that retrieval unchanged and removes a candidate when either endpoint belongs
to a STOP interval in an image-only motion CSV.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/matplotlib-{os.getuid()}")

from LoopModels.LoopModel import LoopDetector
from loop_utils.config_utils import load_config


LoopClosure = tuple[int, int, float]
RejectedLoopClosure = tuple[int, int, float, str]


def load_motion_states(path: str | Path) -> dict[int, str]:
    """Load frame states from either the new or legacy motion CSV schema."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Motion profile not found: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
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
                f"{path} must contain a 'state' or 'predicted_state' column"
            )

        states: dict[int, str] = {}
        for row_index, row in enumerate(reader):
            frame = row_index if frame_column is None else int(row[frame_column])
            if frame < 0:
                raise ValueError(f"Negative frame index {frame} in {path}")
            if frame in states:
                raise ValueError(f"Duplicate frame index {frame} in {path}")
            states[frame] = row[state_column].strip().lower()

    if not states:
        raise ValueError(f"Motion profile is empty: {path}")
    return states


def filter_stop_loop_closures(
    loop_closures: list[LoopClosure],
    motion_states: dict[int, str],
    stop_radius: int = 0,
    strict: bool = True,
) -> tuple[list[LoopClosure], list[RejectedLoopClosure]]:
    """Reject a loop when either endpoint is STOP within ``stop_radius`` frames."""
    stop_radius = int(stop_radius)
    if stop_radius < 0:
        raise ValueError("stop_radius must be >= 0")
    kept: list[LoopClosure] = []
    rejected: list[RejectedLoopClosure] = []

    def stop_frames_near(frame: int) -> list[int]:
        return [
            index
            for index in range(frame - stop_radius, frame + stop_radius + 1)
            if motion_states.get(index) == "stop"
        ]

    for first, second, similarity in loop_closures:
        missing = [frame for frame in (first, second) if frame not in motion_states]
        if missing:
            message = f"missing motion state for frame(s) {missing}"
            if strict:
                raise ValueError(message)
            kept.append((first, second, similarity))
            continue

        first_stops = stop_frames_near(first)
        second_stops = stop_frames_near(second)
        reasons = []
        if first_stops:
            reasons.append(f"frame {first} is in/near STOP {first_stops}")
        if second_stops:
            reasons.append(f"frame {second} is in/near STOP {second_stops}")
        if reasons:
            rejected.append((first, second, similarity, "; ".join(reasons)))
        else:
            kept.append((first, second, similarity))

    return kept, rejected


def save_loop_motion_plot(
    path: str | Path,
    poses_path: str | Path,
    kept: list[LoopClosure],
    rejected: list[RejectedLoopClosure],
    radius: int = 5,
) -> None:
    """Draw kept/rejected loop neighborhoods on a KITTI GT trajectory."""
    import matplotlib.pyplot as plt
    import numpy as np

    radius = int(radius)
    if radius < 0:
        raise ValueError("plot radius must be >= 0")

    pose_rows = np.loadtxt(Path(poses_path), dtype=np.float64).reshape(-1, 3, 4)
    xy = pose_rows[:, [0, 2], 3]
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(11, 9))
    axis.plot(
        xy[:, 0],
        xy[:, 1],
        color="#475569",
        linewidth=2.2,
        label="Ground-truth trajectory",
        zorder=1,
    )

    groups = (
        (kept, "#16a34a", "KEEP"),
        (rejected, "#dc2626", "REJECT (STOP)"),
    )
    for loops, color, decision in groups:
        for first, second, similarity, *_ in loops:
            if first >= len(xy) or second >= len(xy):
                print(
                    f"[LoopMotion] skip plot loop ({first}, {second}): "
                    f"GT has {len(xy)} poses"
                )
                continue

            for center in (first, second):
                start = max(0, center - radius)
                end = min(len(xy), center + radius + 1)
                neighborhood = xy[start:end]
                axis.plot(
                    neighborhood[:, 0],
                    neighborhood[:, 1],
                    color=color,
                    linewidth=1.4,
                    zorder=3,
                )
                axis.scatter(
                    neighborhood[:, 0],
                    neighborhood[:, 1],
                    s=18,
                    color=color,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=4,
                )
                axis.annotate(
                    str(center),
                    xy=(xy[center, 0], xy[center, 1]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    color=color,
                    fontsize=8,
                    fontweight="bold",
                    zorder=5,
                )

            axis.plot(
                xy[[first, second], 0],
                xy[[first, second], 1],
                color=color,
                linestyle="--",
                linewidth=1.1,
                alpha=0.8,
                label=(
                    f"{decision}: {first}<->{second} "
                    f"(similarity={similarity:.4f})"
                ),
                zorder=2,
            )

    axis.set_title(
        "Loop decisions on ground-truth trajectory "
        f"(endpoint neighborhood = +/-{radius} frames)"
    )
    axis.axis("equal")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[LoopMotion] wrote {output}")


class LoopMotionDetector(LoopDetector):
    """Run SALAD retrieval, then reject loop endpoints classified as STOP."""

    def __init__(
        self,
        image_dir: str | Path,
        motion_profile: str | Path,
        output: str | Path = "loop_closures.txt",
        config: dict | None = None,
        stop_radius: int | None = None,
        strict_motion_frames: bool | None = None,
        rejected_output: str | Path | None = None,
    ) -> None:
        if config is None:
            raise ValueError("config is required")
        super().__init__(image_dir=str(image_dir), output=str(output), config=config)

        filter_config = config.get("Loop", {}).get("MotionFilter", {})
        self.motion_profile = Path(motion_profile).expanduser().resolve()
        self.motion_states = load_motion_states(self.motion_profile)
        self.stop_radius = int(
            filter_config.get("stop_radius", 0)
            if stop_radius is None
            else stop_radius
        )
        self.strict_motion_frames = bool(
            filter_config.get("strict_motion_frames", True)
            if strict_motion_frames is None
            else strict_motion_frames
        )
        self.rejected_output = (
            Path(rejected_output).expanduser().resolve()
            if rejected_output is not None
            else Path(output).expanduser().resolve().with_name(
                f"{Path(output).stem}_rejected_stop.txt"
            )
        )
        self.raw_loop_closures: list[LoopClosure] = []
        self.rejected_stop_loops: list[RejectedLoopClosure] = []

    def find_loop_closures(self) -> list[LoopClosure]:
        candidates = super().find_loop_closures()
        self.raw_loop_closures = list(candidates)
        kept, rejected = filter_stop_loop_closures(
            candidates,
            self.motion_states,
            stop_radius=self.stop_radius,
            strict=self.strict_motion_frames,
        )
        self.loop_closures = kept
        self.rejected_stop_loops = rejected
        print(
            "[LoopMotion] STOP filter: "
            f"kept {len(kept)}/{len(candidates)}, rejected {len(rejected)} "
            f"(stop_radius={self.stop_radius})"
        )
        return kept

    def save_results(self) -> None:
        Path(self.output).expanduser().resolve().parent.mkdir(
            parents=True, exist_ok=True
        )
        super().save_results()
        self.rejected_output.parent.mkdir(parents=True, exist_ok=True)
        with self.rejected_output.open("w", encoding="utf-8") as handle:
            handle.write(
                "# SALAD loop candidates rejected by image-motion STOP filter\n"
            )
            handle.write("# frame1, frame2, similarity, reason\n")
            for first, second, similarity, reason in self.rejected_stop_loops:
                handle.write(
                    f"{first}, {second}, {similarity:.4f}, {reason}\n"
                )
        print(f"[LoopMotion] wrote {self.rejected_output}")


# Convenient name matching this module's filename.
LoopMotionModel = LoopMotionDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SALAD loop detection with image-motion STOP filtering"
    )
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--motion_profile", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("loop_closures.txt"))
    parser.add_argument("--stop_radius", type=int, default=None)
    parser.add_argument("--rejected_output", type=Path, default=None)
    parser.add_argument(
        "--poses",
        type=Path,
        default=None,
        help="Optional KITTI poses used only for the loop decision plot",
    )
    parser.add_argument("--plot", type=Path, default=None)
    parser.add_argument("--plot_radius", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(str(args.config.expanduser().resolve()))
    detector = LoopMotionDetector(
        image_dir=args.image_dir,
        motion_profile=args.motion_profile,
        output=args.output,
        config=config,
        stop_radius=args.stop_radius,
        rejected_output=args.rejected_output,
    )
    detector.run()
    if args.poses is not None:
        plot_path = (
            args.plot
            if args.plot is not None
            else args.output.with_name(f"{args.output.stem}_decisions.png")
        )
        save_loop_motion_plot(
            plot_path,
            args.poses,
            detector.loop_closures,
            detector.rejected_stop_loops,
            radius=args.plot_radius,
        )


if __name__ == "__main__":
    main()
