#!/usr/bin/env python3
"""Create a causal image/motion/loop debug video for a driving sequence.

Every rendered frame contains only the current and earlier timestamps. The GT
trajectory is used solely as a drawing surface; it is never used by motion or
loop prediction.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


STATE_COLORS = {
    "stop": (255, 0, 0),       # blue in BGR
    "straight": (0, 170, 0),
    "turn": (0, 0, 255),
}
KEEP_COLOR = (0, 180, 0)
REJECT_COLOR = (0, 0, 255)
BACKGROUND = (248, 250, 252)
TEXT = (30, 41, 59)
TRACK = (100, 116, 139)


def transcode_h264(temp_path: Path, output: Path) -> None:
    """Convert OpenCV's broadly writable mp4v stream to browser-safe H.264."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg is required to create an H.264 MP4 compatible with VS Code"
        )
    encoded_path = output.with_name(f"{output.stem}.h264.tmp{output.suffix}")
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(temp_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(encoded_path),
    ]
    try:
        subprocess.run(command, check=True)
        encoded_path.replace(output)
    finally:
        if encoded_path.exists():
            encoded_path.unlink()
        if temp_path.exists():
            temp_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Causal 2x2 visualization of images, angle, motion GT, and loops"
    )
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--motion_csv", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--kept_loops", type=Path, required=True)
    parser.add_argument("--rejected_loops", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--frame_step", type=int, default=1)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--loop_hold_frames",
        type=int,
        default=20,
        help="How long to keep the matched historical image visible after a loop event",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Optional PNG; defaults to OUTPUT with _preview.png suffix",
    )
    return parser.parse_args()


def image_paths_in(directory: Path) -> list[Path]:
    extensions = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    if not paths:
        raise ValueError(f"No images found in {directory}")
    return paths


def read_motion(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    states = np.asarray([row["state"].strip().lower() for row in rows])
    angles = np.asarray(
        [float(row["trajectory_interior_angle_deg"]) for row in rows],
        dtype=np.float64,
    )
    return states, np.clip(angles, 0.0, 180.0)


def read_poses(path: Path) -> np.ndarray:
    if path.is_dir():
        pose_paths = sorted(path.glob("*.txt"))
        if not pose_paths:
            raise ValueError(f"No pose files found in {path}")
        centers = []
        for pose_path in pose_paths:
            pose = np.loadtxt(pose_path, dtype=np.float64)
            if pose.shape == (3, 4):
                centers.append(pose[:3, 3])
            elif pose.shape == (4, 4):
                centers.append(pose[:3, 3])
            else:
                raise ValueError(
                    f"Expected a 3x4 or 4x4 pose in {pose_path}; got {pose.shape}"
                )
        xyz = np.asarray(centers, dtype=np.float64)
        centered = xyz - np.mean(xyz, axis=0, keepdims=True)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        return centered @ axes[:2].T

    rows = np.loadtxt(path, dtype=np.float64).reshape(-1, 3, 4)
    return rows[:, [0, 2], 3]


def read_kept_loops(path: Path) -> list[tuple[int, int, float, str]]:
    loops = []
    if not path.is_file():
        return loops
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = [field.strip() for field in line.split(",")]
            if len(fields) >= 3:
                loops.append((int(fields[0]), int(fields[1]), float(fields[2]), "keep"))
    return loops


def read_rejected_loops(path: Path) -> list[tuple[int, int, float, str]]:
    loops = []
    if not path.is_file():
        return loops
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = [field.strip() for field in line.split(",", maxsplit=3)]
            if len(fields) >= 3:
                loops.append((int(fields[0]), int(fields[1]), float(fields[2]), "reject"))
    return loops


def trajectory_pixels(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    margin_x = 55
    margin_top = 58
    margin_bottom = 35
    low = np.min(xy, axis=0)
    high = np.max(xy, axis=0)
    span = np.maximum(high - low, 1e-9)
    usable_width = max(1, width - 2 * margin_x)
    usable_height = max(1, height - margin_top - margin_bottom)
    scale = min(usable_width / span[0], usable_height / span[1])
    drawn_width, drawn_height = span * scale
    offset_x = margin_x + 0.5 * (usable_width - drawn_width)
    offset_y = margin_top + 0.5 * (usable_height - drawn_height)
    pixels = np.empty_like(xy, dtype=np.float64)
    pixels[:, 0] = offset_x + (xy[:, 0] - low[0]) * scale
    pixels[:, 1] = offset_y + drawn_height - (xy[:, 1] - low[1]) * scale
    return np.rint(pixels).astype(np.int32)


def title(canvas: np.ndarray, text: str) -> None:
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (226, 232, 240), -1)
    cv2.putText(
        canvas,
        text,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        TEXT,
        2,
        cv2.LINE_AA,
    )


def place_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    available_height = height - 44
    scale = min(width / image.shape[1], available_height / image.shape[0])
    resized = cv2.resize(
        image,
        (
            max(1, int(round(image.shape[1] * scale))),
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )
    x = (width - resized.shape[1]) // 2
    y = 44 + (available_height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def angle_color(angle: float) -> tuple[int, int, int]:
    # OpenCV TURBO runs blue->green->red. Mapping angle directly makes
    # low/turn values blue and 180-degree straight values red.
    value = np.uint8([[round(255.0 * float(angle) / 180.0)]])
    color = cv2.applyColorMap(value, cv2.COLORMAP_TURBO)[0, 0]
    return int(color[0]), int(color[1]), int(color[2])


def draw_angle_legend(canvas: np.ndarray) -> None:
    x0 = canvas.shape[1] - 34
    y0, y1 = 58, canvas.shape[0] - 30
    values = np.linspace(255, 0, max(1, y1 - y0), dtype=np.uint8)[:, None]
    gradient = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
    canvas[y0:y1, x0:x0 + 14] = gradient
    cv2.putText(canvas, "180", (x0 - 42, y0 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT, 1)
    cv2.putText(canvas, "165", (x0 - 42, y0 + int((180 - 165) / 180 * (y1 - y0))), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT, 1)
    cv2.putText(canvas, "0", (x0 - 20, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT, 1)


def draw_motion_legend(canvas: np.ndarray) -> None:
    x = 15
    for state in ("straight", "turn", "stop"):
        cv2.circle(canvas, (x, canvas.shape[0] - 17), 5, STATE_COLORS[state], -1)
        cv2.putText(canvas, state.upper(), (x + 9, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT, 1)
        x += 102


def overlay_matched_image(
    canvas: np.ndarray,
    image: np.ndarray,
    label: str,
) -> None:
    box_width = min(320, canvas.shape[1] // 2)
    box_height = min(190, canvas.shape[0] // 2)
    preview = place_image(image, box_width, box_height)
    cv2.rectangle(preview, (0, 0), (box_width, 38), (226, 232, 240), -1)
    cv2.putText(
        preview,
        label,
        (8, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        TEXT,
        1,
        cv2.LINE_AA,
    )
    x = canvas.shape[1] - box_width - 12
    y = 54
    canvas[y:y + box_height, x:x + box_width] = preview
    cv2.rectangle(canvas, (x, y), (x + box_width, y + box_height), (15, 23, 42), 2)


def render(args: argparse.Namespace) -> None:
    image_paths = image_paths_in(args.image_dir.expanduser().resolve())
    states, angles = read_motion(args.motion_csv.expanduser().resolve())
    xy = read_poses(args.poses.expanduser().resolve())
    frame_count = min(len(image_paths), len(states), len(xy))
    if frame_count < 2:
        raise ValueError("At least two synchronized frames are required")
    image_paths = image_paths[:frame_count]
    states = states[:frame_count]
    angles = angles[:frame_count]
    xy = xy[:frame_count]

    loops = read_kept_loops(args.kept_loops.expanduser().resolve())
    loops += read_rejected_loops(args.rejected_loops.expanduser().resolve())
    loops = [loop for loop in loops if max(loop[0], loop[1]) < frame_count]
    loops_by_current: dict[int, list[tuple[int, int, float, str]]] = defaultdict(list)
    for loop in loops:
        loops_by_current[max(loop[0], loop[1])].append(loop)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer_path = output.with_name(f"{output.stem}.mp4v.tmp.mp4")
    preview_path = (
        args.preview.expanduser().resolve()
        if args.preview is not None
        else output.with_name(f"{output.stem}_preview.png")
    )
    width = int(args.width)
    height = int(args.height)
    panel_width = width // 2
    panel_height = height // 2
    writer = cv2.VideoWriter(
        str(writer_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {output}")

    pixels = trajectory_pixels(xy, panel_width, panel_height)
    heat_history = np.full((panel_height, panel_width, 3), BACKGROUND, dtype=np.uint8)
    motion_history = heat_history.copy()
    loop_history = heat_history.copy()
    active_loop: tuple[int, int, float, str] | None = None
    active_until = -1
    first_loop_frame = min(loops_by_current, default=frame_count - 1)
    preview_written = False
    frame_step = max(1, int(args.frame_step))

    try:
        for frame in range(frame_count):
            point = tuple(int(value) for value in pixels[frame])
            if frame > 0:
                previous = tuple(int(value) for value in pixels[frame - 1])
                cv2.line(heat_history, previous, point, angle_color(angles[frame]), 3, cv2.LINE_AA)
                state_color = STATE_COLORS.get(str(states[frame]), (0, 0, 0))
                cv2.line(motion_history, previous, point, state_color, 3, cv2.LINE_AA)
                cv2.line(loop_history, previous, point, TRACK, 2, cv2.LINE_AA)
            cv2.circle(heat_history, point, 2, angle_color(angles[frame]), -1, cv2.LINE_AA)
            cv2.circle(motion_history, point, 2, STATE_COLORS.get(str(states[frame]), (0, 0, 0)), -1, cv2.LINE_AA)

            for loop in loops_by_current.get(frame, []):
                first, second, similarity, decision = loop
                color = KEEP_COLOR if decision == "keep" else REJECT_COLOR
                cv2.line(
                    loop_history,
                    tuple(pixels[first]),
                    tuple(pixels[second]),
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.circle(loop_history, tuple(pixels[first]), 6, color, -1, cv2.LINE_AA)
                cv2.circle(loop_history, tuple(pixels[second]), 6, color, -1, cv2.LINE_AA)
                active_loop = loop
                active_until = frame + max(1, int(args.loop_hold_frames))

            if frame % frame_step != 0 and frame != frame_count - 1:
                continue
            image = cv2.imread(str(image_paths[frame]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read {image_paths[frame]}")

            image_panel = place_image(image, panel_width, panel_height)
            title(image_panel, f"IMAGE | current frame={frame}/{frame_count - 1}")
            status_text = (
                f"state={str(states[frame]).upper()}  "
                f"angle={angles[frame]:.1f} deg"
            )
            cv2.rectangle(
                image_panel,
                (8, panel_height - 39),
                (430, panel_height - 5),
                (15, 23, 42),
                -1,
            )
            cv2.putText(
                image_panel,
                status_text,
                (16, panel_height - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            heat_panel = heat_history.copy()
            cv2.circle(heat_panel, point, 7, (255, 255, 255), 2, cv2.LINE_AA)
            title(heat_panel, f"ANGLE HEATMAP | history 0..{frame} only")
            draw_angle_legend(heat_panel)

            motion_panel = motion_history.copy()
            cv2.circle(motion_panel, point, 7, (0, 165, 255), 2, cv2.LINE_AA)
            title(motion_panel, f"MOTION ON GT | history 0..{frame} only")
            draw_motion_legend(motion_panel)

            loop_panel = loop_history.copy()
            cv2.circle(loop_panel, point, 7, (0, 165, 255), 2, cv2.LINE_AA)
            title(loop_panel, f"LOOPS ON GT | revealed through frame {frame}")
            cv2.circle(loop_panel, (16, panel_height - 17), 5, KEEP_COLOR, -1)
            cv2.putText(loop_panel, "KEEP", (26, panel_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT, 1)
            cv2.circle(loop_panel, (92, panel_height - 17), 5, REJECT_COLOR, -1)
            cv2.putText(loop_panel, "REJECT STOP", (102, panel_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT, 1)

            if active_loop is not None and frame <= active_until:
                first, second, similarity, decision = active_loop
                current = max(first, second)
                matched = min(first, second)
                matched_image = cv2.imread(str(image_paths[matched]), cv2.IMREAD_COLOR)
                if matched_image is not None:
                    overlay_matched_image(
                        loop_panel,
                        matched_image,
                        f"{decision.upper()} {current}<->{matched}  sim={similarity:.3f}",
                    )

            canvas = np.full((height, width, 3), (255, 255, 255), dtype=np.uint8)
            canvas[:panel_height, :panel_width] = image_panel
            canvas[:panel_height, panel_width:] = heat_panel
            canvas[panel_height:, :panel_width] = motion_panel
            canvas[panel_height:, panel_width:] = loop_panel
            cv2.line(canvas, (panel_width, 0), (panel_width, height), (15, 23, 42), 2)
            cv2.line(canvas, (0, panel_height), (width, panel_height), (15, 23, 42), 2)
            writer.write(canvas)

            if not preview_written and frame >= first_loop_frame:
                cv2.imwrite(str(preview_path), canvas)
                preview_written = True
            if frame == frame_count - 1 and not preview_written:
                cv2.imwrite(str(preview_path), canvas)
                preview_written = True

            if frame % 250 == 0 or frame == frame_count - 1:
                print(f"[CausalViz] rendered source frame {frame + 1}/{frame_count}")
    finally:
        writer.release()

    transcode_h264(writer_path, output)

    print(f"[CausalViz] wrote {output}")
    print(f"[CausalViz] wrote {preview_path}")
    print("[CausalViz] GT is visualization-only; displayed history never includes future points")


def main() -> None:
    render(parse_args())


if __name__ == "__main__":
    main()
