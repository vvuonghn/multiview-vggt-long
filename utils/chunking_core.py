"""Core turn-aware chunk algorithms plus compatibility pixel-motion helpers.

New code uses :mod:`utils.motion` for R/T motion and :mod:`utils.chunking` as
the public artifact-driven planning API.  Pixel-motion helpers remain here
temporarily only for compatibility with older experiments and tests.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MotionProfile:
    turn_score: np.ndarray
    parallax: np.ndarray
    matches: np.ndarray
    inlier_ratio: np.ndarray
    states: np.ndarray


def _smooth(values, radius):
    values = np.asarray(values, dtype=np.float64)
    radius = max(0, int(radius))
    if radius == 0 or len(values) < 3:
        return values.copy()
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / max(radius, 1)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def classify_turn_states(
    scores,
    enter_threshold,
    exit_threshold,
    enter_frames=2,
    exit_frames=3,
    merge_gap=3,
    min_turn_frames=1,
):
    """Classify a smoothed score with hysteresis into LINEAR and TURN."""
    scores = np.asarray(scores, dtype=np.float64)
    intervals = []
    in_turn = False
    high_run = 0
    low_run = 0
    start = 0

    for frame, score in enumerate(scores):
        if not in_turn:
            high_run = high_run + 1 if score > float(enter_threshold) else 0
            if high_run >= int(enter_frames):
                start = frame - high_run + 1
                in_turn = True
                low_run = 0
        else:
            low_run = low_run + 1 if score < float(exit_threshold) else 0
            if low_run >= int(exit_frames):
                intervals.append((start, frame - low_run + 1))
                in_turn = False
                high_run = 0
                low_run = 0
    if in_turn:
        intervals.append((start, len(scores)))

    merged = []
    for start, end in intervals:
        if merged and start - merged[-1][1] <= int(merge_gap):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    merged = [
        (start, end)
        for start, end in merged
        if end - start >= int(min_turn_frames)
    ]

    states = np.full(len(scores), "linear", dtype="<U6")
    for start, end in merged:
        states[start:end] = "turn"
    return states, merged


def merge_low_motion_gaps(
    states,
    parallax,
    max_median_parallax,
    max_gap_frames,
):
    """Protect a low-motion LINEAR gap bounded by TURN on both sides.

    This replaces the GT-scaled distance heuristic used by the original
    visualization. Frames are retained; only their planning state changes.
    """
    states = np.asarray(states).copy()
    parallax = np.asarray(parallax, dtype=np.float64)
    filled = []
    cursor = 0
    while cursor < len(states):
        end = cursor + 1
        while end < len(states) and states[end] == states[cursor]:
            end += 1
        bounded_by_turn = (
            states[cursor] == "linear"
            and cursor > 0
            and end < len(states)
            and states[cursor - 1] == "turn"
            and states[end] == "turn"
        )
        if bounded_by_turn and end - cursor <= int(max_gap_frames):
            gap_values = parallax[cursor:end]
            finite = gap_values[np.isfinite(gap_values)]
            median_parallax = float(np.median(finite)) if len(finite) else float("inf")
            if median_parallax <= float(max_median_parallax):
                states[cursor:end] = "turn"
                filled.append((cursor, end, median_parallax))
        cursor = end
    return states, filled


def _read_gray(path, max_width):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read motion image: {path}")
    scale = 1.0
    if int(max_width) > 0 and image.shape[1] > int(max_width):
        scale = float(max_width) / float(image.shape[1])
        height = max(1, int(round(image.shape[0] * scale)))
        image = cv2.resize(image, (int(max_width), height), interpolation=cv2.INTER_AREA)
    return image, scale


def _estimate_pair_motion(
    matcher,
    previous_features,
    current_features,
    image_width,
    cfg,
):
    """Estimate a calibration-free turn score from pixel correspondences.

    The score is the absolute median horizontal displacement of affine-RANSAC
    inliers, expressed as a percentage of image width. Forward motion tends to
    produce balanced left/right flow, whereas a vehicle turn produces a
    coherent horizontal shift.
    """
    previous_keypoints, previous_descriptors = previous_features
    current_keypoints, current_descriptors = current_features
    if previous_descriptors is None or current_descriptors is None:
        return 0.0, 0.0, 0, 0.0

    candidates = matcher.knnMatch(previous_descriptors, current_descriptors, k=2)
    ratio_threshold = float(cfg.get("match_ratio", 0.75))
    matches = [
        first
        for first, second in candidates
        if first.distance < ratio_threshold * second.distance
    ]
    if len(matches) < int(cfg.get("min_matches", 30)):
        return 0.0, 0.0, len(matches), 0.0

    previous_points = np.float32(
        [previous_keypoints[match.queryIdx].pt for match in matches]
    )
    current_points = np.float32(
        [current_keypoints[match.trainIdx].pt for match in matches]
    )
    parallax = float(
        np.median(np.linalg.norm(current_points - previous_points, axis=1))
    )
    affine, affine_mask = cv2.estimateAffinePartial2D(
        previous_points,
        current_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(cfg.get("ransac_threshold", 1.5)),
        maxIters=int(cfg.get("ransac_max_iterations", 2000)),
        confidence=float(cfg.get("ransac_probability", 0.999)),
        refineIters=int(cfg.get("ransac_refine_iterations", 10)),
    )
    if affine is None or affine_mask is None:
        return 0.0, parallax, len(matches), 0.0

    inlier_mask = affine_mask[:, 0].astype(bool)
    geometric_inliers = int(np.count_nonzero(inlier_mask))
    inlier_ratio = geometric_inliers / max(len(matches), 1)
    if (
        geometric_inliers < int(
            cfg.get("min_motion_inliers", cfg.get("min_pose_inliers", 10))
        )
        or inlier_ratio < float(cfg.get("min_inlier_ratio", 0.15))
    ):
        return 0.0, parallax, len(matches), inlier_ratio

    inlier_flow = current_points[inlier_mask] - previous_points[inlier_mask]
    parallax = float(np.median(np.linalg.norm(inlier_flow, axis=1)))
    horizontal_shift = float(np.median(inlier_flow[:, 0]))
    turn_score = 100.0 * abs(horizontal_shift) / max(float(image_width), 1.0)
    return turn_score, parallax, len(matches), inlier_ratio


def estimate_motion_profile(image_paths, cfg):
    """Estimate an image-only, calibration-free turn profile."""
    image_paths = list(image_paths)
    if not image_paths:
        empty = np.empty(0, dtype=np.float64)
        return MotionProfile(empty, empty, empty.astype(np.int64), empty, np.empty(0, dtype="<U6"))

    previous_image, resize_scale = _read_gray(
        image_paths[0], cfg.get("max_width", 640)
    )
    sift = cv2.SIFT_create(
        nfeatures=int(cfg.get("sift_features", 5000)),
        contrastThreshold=float(cfg.get("sift_contrast_threshold", 0.02)),
    )
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    previous_features = sift.detectAndCompute(previous_image, None)

    scores = [0.0]
    parallaxes = [0.0]
    match_counts = [0]
    inlier_ratios = [0.0]
    for frame, image_path in enumerate(image_paths[1:], start=1):
        image, current_scale = _read_gray(image_path, cfg.get("max_width", 640))
        if not np.isclose(resize_scale, current_scale):
            raise ValueError("Motion input image scales are inconsistent")
        current_features = sift.detectAndCompute(image, None)
        angle, parallax, matches, inlier_ratio = _estimate_pair_motion(
            matcher,
            previous_features,
            current_features,
            image.shape[1],
            cfg,
        )
        scores.append(angle)
        parallaxes.append(parallax)
        match_counts.append(matches)
        inlier_ratios.append(inlier_ratio)
        previous_features = current_features
        if frame % int(cfg.get("print_every", 100)) == 0 or frame == len(image_paths) - 1:
            print(f"[MotionAware] estimated {frame + 1}/{len(image_paths)} timestamps")

    scores = _smooth(scores, cfg.get("smooth_radius", 2))
    parallaxes = _smooth(parallaxes, cfg.get("smooth_radius", 2))
    states, intervals = classify_turn_states(
        scores,
        cfg.get("turn_enter_threshold", 0.5),
        cfg.get("turn_exit_threshold", 0.25),
        cfg.get("turn_enter_frames", 2),
        cfg.get("turn_exit_frames", 3),
        cfg.get("merge_turn_gap", 15),
        cfg.get("min_turn_frames", 12),
    )
    filled_gaps = []
    if bool(cfg.get("merge_low_motion_gaps", True)):
        states, filled_gaps = merge_low_motion_gaps(
            states,
            parallaxes,
            cfg.get("low_motion_parallax_threshold", 1.0),
            cfg.get("low_motion_max_gap_frames", 120),
        )
        intervals = state_intervals(states, "turn")
    print(
        f"[MotionAware] linear={(states == 'linear').sum()} "
        f"turn={(states == 'turn').sum()} intervals={intervals} "
        f"filled_low_motion_gaps={filled_gaps}"
    )
    return MotionProfile(
        turn_score=scores,
        parallax=parallaxes,
        matches=np.asarray(match_counts, dtype=np.int64),
        inlier_ratio=np.asarray(inlier_ratios, dtype=np.float64),
        states=states,
    )


def state_intervals(states, state="turn"):
    states = np.asarray(states)
    selected = np.flatnonzero(states == state)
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


def _balanced_linear_chunks(start, end, target_size):
    length = int(end) - int(start)
    if length <= 0:
        return []
    count = max(1, int(round(length / int(target_size))))
    boundaries = np.rint(np.linspace(start, end, count + 1)).astype(int)
    return [
        {
            "start": int(boundaries[index]),
            "end": int(boundaries[index + 1]),
            "kind": "linear_fill",
            "turn_centers": [],
        }
        for index in range(count)
        if boundaries[index + 1] > boundaries[index]
    ]


def build_turn_aware_core_chunks(states, target_size):
    """Reproduce the turn-centered, contiguous core plan used by chunk.png."""
    states = np.asarray(states)
    frame_count = len(states)
    target_size = int(target_size)
    if frame_count == 0:
        return []
    if target_size <= 0:
        raise ValueError("target_size must be positive")

    half = target_size // 2
    protected = []
    for turn_start, turn_end in state_intervals(states, "turn"):
        center = (turn_start + turn_end - 1) // 2
        start = center - half
        end = start + target_size
        if start < 0:
            end -= start
            start = 0
        if end > frame_count:
            start -= end - frame_count
            end = frame_count
            start = max(start, 0)
        start = min(start, turn_start)
        end = max(end, turn_end)
        protected.append(
            {
                "start": int(start),
                "end": int(end),
                "kind": "turn_centered",
                "turn_centers": [int(center)],
            }
        )

    merged = []
    for chunk in protected:
        if merged and chunk["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], chunk["end"])
            merged[-1]["turn_centers"].extend(chunk["turn_centers"])
        else:
            merged.append(chunk)

    if merged and merged[0]["start"] < half:
        merged[0]["start"] = 0
    if merged and frame_count - merged[-1]["end"] < half:
        merged[-1]["end"] = frame_count
    compact = []
    for chunk in merged:
        if compact and chunk["start"] - compact[-1]["end"] < half:
            compact[-1]["end"] = chunk["end"]
            compact[-1]["turn_centers"].extend(chunk["turn_centers"])
        else:
            compact.append(chunk)

    chunks = []
    cursor = 0
    for protected_chunk in compact:
        chunks.extend(_balanced_linear_chunks(cursor, protected_chunk["start"], target_size))
        chunks.append(protected_chunk)
        cursor = protected_chunk["end"]
    chunks.extend(_balanced_linear_chunks(cursor, frame_count, target_size))

    if not chunks:
        chunks = _balanced_linear_chunks(0, frame_count, target_size)
    for chunk_id, chunk in enumerate(chunks):
        chunk["id"] = chunk_id
        chunk["size"] = chunk["end"] - chunk["start"]

    if chunks[0]["start"] != 0 or chunks[-1]["end"] != frame_count:
        raise RuntimeError("Turn-aware core chunks do not cover the sequence")
    if any(left["end"] != right["start"] for left, right in zip(chunks, chunks[1:])):
        raise RuntimeError("Turn-aware core chunks are not contiguous")
    return chunks


def add_preceding_overlap(core_chunks, overlap):
    """Prepend overlap to each core after the first, matching runner alignment."""
    overlap = int(overlap)
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    inference_ranges = []
    for index, chunk in enumerate(core_chunks):
        start = int(chunk["start"])
        end = int(chunk["end"])
        if index > 0:
            if start < overlap:
                raise ValueError("First core is shorter than the requested overlap")
            start -= overlap
        inference_ranges.append((start, end))

    for previous, current in zip(inference_ranges, inference_ranges[1:]):
        actual_overlap = previous[1] - current[0]
        if actual_overlap != overlap:
            raise RuntimeError(
                f"Expected {overlap} overlapping timestamps, got {actual_overlap}"
            )
    return inference_ranges


def _fixed_linear_fill(start, end, size, min_overlap, max_overlap):
    """Tile an anchored interval using only fixed-size linear windows."""
    start = int(start)
    end = int(end)
    length = end - start
    if length <= 0:
        return []
    if length < size:
        raise ValueError(
            f"Interval [{start},{end}) is too short for a fixed window of {size}"
        )
    if length == size:
        starts = [start]
    else:
        total_advance = length - size
        min_stride = size - max_overlap
        max_stride = size - min_overlap
        step_count = next(
            (
                count
                for count in range(1, total_advance + 1)
                if count * min_stride <= total_advance <= count * max_stride
            ),
            None,
        )
        if step_count is None:
            raise ValueError(
                f"Cannot tile [{start},{end}) with size={size} and "
                f"overlap={min_overlap}..{max_overlap}"
            )
        base_stride, remainder = divmod(total_advance, step_count)
        strides = [
            base_stride + (1 if index < remainder else 0)
            for index in range(step_count)
        ]
        starts = [start]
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


def _turn_block(region, frame_count, turn_size, min_overlap, max_overlap):
    """Tile one merged TURN region using only fixed-size TURN windows."""
    region_start = int(region["start"])
    region_end = int(region["end"])
    region_length = region_end - region_start
    max_start = frame_count - turn_size
    if region_length <= turn_size:
        span = turn_size
        region_center = (region_start + region_end - 1) // 2
        desired_start = region_center - span // 2
        starts = [
            min(
                max(desired_start, region_end - turn_size, 0),
                region_start,
                max_start,
            )
        ]
    else:
        max_stride = turn_size - min_overlap
        min_stride = turn_size - max_overlap
        step_count = max(1, int(np.ceil((region_length - turn_size) / max_stride)))
        stride = max(
            min_stride,
            int(np.ceil((region_length - turn_size) / step_count)),
        )
        stride = min(stride, max_stride)
        span = turn_size + step_count * stride
        block_start = (region_start + region_end - span) // 2
        block_start = min(max(block_start, 0), frame_count - span)
        starts = [block_start + index * stride for index in range(step_count + 1)]

    windows = [
        {
            "start": int(start),
            "end": int(start + turn_size),
            "kind": "turn_centered",
            "turn_centers": [],
        }
        for start in starts
    ]
    for center in region["turn_centers"]:
        owner = min(
            range(len(windows)),
            key=lambda index: abs(
                center - (windows[index]["start"] + windows[index]["end"] - 1) / 2.0
            ),
        )
        windows[owner]["turn_centers"].append(int(center))
    return windows


def build_bounded_turn_aware_windows(
    states,
    linear_size=40,
    turn_size=50,
    max_size=50,
    min_overlap=15,
    max_overlap=25,
    turn_merge_gap=20,
):
    """Build a fixed-size, turn-first chunk plan.

    TURN regions are merged and tiled first using exactly ``turn_size`` frames.
    Remaining spans use exactly ``linear_size`` frames. Window starts are
    balanced so every adjacent overlap stays within the requested bounds.
    """
    states = np.asarray(states)
    frame_count = len(states)
    linear_size = int(linear_size)
    turn_size = int(turn_size)
    max_size = int(max_size)
    min_overlap = int(min_overlap)
    max_overlap = int(max_overlap)
    turn_merge_gap = max(0, int(turn_merge_gap))
    if frame_count == 0:
        return []
    if frame_count < max(linear_size, turn_size):
        raise ValueError("Sequence is shorter than the requested fixed chunk sizes")
    if min(linear_size, turn_size, max_size) <= 0:
        raise ValueError("window sizes must be positive")
    if linear_size > max_size or turn_size > max_size:
        raise ValueError("linear_size and turn_size must not exceed max_size")
    if not 0 <= min_overlap <= max_overlap < min(linear_size, turn_size):
        raise ValueError(
            "Expected 0 <= min_overlap <= max_overlap < window sizes"
        )

    raw_turn_intervals = state_intervals(states, "turn")
    turn_regions = []
    for start, end in raw_turn_intervals:
        center = (start + end - 1) // 2
        if turn_regions and start - turn_regions[-1]["end"] <= turn_merge_gap:
            turn_regions[-1]["end"] = end
            turn_regions[-1]["turn_centers"].append(center)
        else:
            turn_regions.append(
                {"start": start, "end": end, "turn_centers": [center]}
            )

    def blocks_for(regions):
        return [
            _turn_block(
                region,
                frame_count,
                turn_size,
                min_overlap,
                max_overlap,
            )
            for region in regions
        ]

    # Merge two TURN regions whenever the space between their fixed blocks
    # cannot be tiled by fixed-size linear windows with bounded overlap.
    while len(turn_regions) > 1:
        blocks = blocks_for(turn_regions)
        merge_index = None
        for index, (left, right) in enumerate(zip(blocks, blocks[1:])):
            left_end = left[-1]["end"]
            right_start = right[0]["start"]
            direct_overlap = left_end - right_start
            if min_overlap <= direct_overlap <= max_overlap:
                continue
            if direct_overlap > max_overlap:
                merge_index = index
                break
            bridge_start = left_end - min_overlap
            bridge_end = right_start + min_overlap
            try:
                _fixed_linear_fill(
                    bridge_start,
                    bridge_end,
                    linear_size,
                    min_overlap,
                    max_overlap,
                )
            except ValueError:
                merge_index = index
                break
        if merge_index is None:
            break
        left = turn_regions[merge_index]
        right = turn_regions[merge_index + 1]
        turn_regions[merge_index:merge_index + 2] = [
            {
                "start": left["start"],
                "end": right["end"],
                "turn_centers": left["turn_centers"] + right["turn_centers"],
            }
        ]

    turn_blocks = blocks_for(turn_regions)
    prefix_windows = None
    if turn_blocks and turn_blocks[0][0]["start"] > 0:
        first_start = turn_blocks[0][0]["start"]
        for boundary_overlap in range(min_overlap, max_overlap + 1):
            try:
                prefix_windows = _fixed_linear_fill(
                    0,
                    first_start + boundary_overlap,
                    linear_size,
                    min_overlap,
                    max_overlap,
                )
                break
            except ValueError:
                continue
        if prefix_windows is None:
            # A short prefix may be impossible to tile with 40-frame linear
            # windows.  Preserve the original TURN block (and therefore TURN
            # coverage) and cover the boundary with fixed 50-frame TURN
            # windows instead of shifting the detected turn away from itself.
            if first_start < turn_size - max_overlap:
                first_window = turn_blocks[0][0]
                first_window["start"] = 0
                first_window["end"] = turn_size
                prefix_windows = []
            for last_start in range(
                max(0, first_start + min_overlap - turn_size),
                first_start + max_overlap - turn_size + 1,
            ):
                if prefix_windows is not None:
                    break
                try:
                    prefix_windows = _fixed_linear_fill(
                        0,
                        last_start + turn_size,
                        turn_size,
                        min_overlap,
                        max_overlap,
                    )
                    for window in prefix_windows:
                        window["kind"] = "turn_centered"
                    break
                except ValueError:
                    continue
            if prefix_windows is None:
                raise ValueError("Cannot cover sequence prefix with fixed windows")

    suffix_windows = None
    if turn_blocks and turn_blocks[-1][-1]["end"] < frame_count:
        last_end = turn_blocks[-1][-1]["end"]
        for boundary_overlap in range(min_overlap, max_overlap + 1):
            try:
                suffix_windows = _fixed_linear_fill(
                    last_end - boundary_overlap,
                    frame_count,
                    linear_size,
                    min_overlap,
                    max_overlap,
                )
                break
            except ValueError:
                continue
        if suffix_windows is None:
            # Symmetric boundary case: retain the detected TURN block and use
            # fixed-size TURN windows to reach the final frame.
            if frame_count - last_end < turn_size - max_overlap:
                last_window = turn_blocks[-1][-1]
                last_window["start"] = frame_count - turn_size
                last_window["end"] = frame_count
                suffix_windows = []
            for first_suffix_start in range(
                last_end - max_overlap,
                last_end - min_overlap + 1,
            ):
                if suffix_windows is not None:
                    break
                try:
                    suffix_windows = _fixed_linear_fill(
                        first_suffix_start,
                        frame_count,
                        turn_size,
                        min_overlap,
                        max_overlap,
                    )
                    for window in suffix_windows:
                        window["kind"] = "turn_centered"
                    break
                except ValueError:
                    continue
            if suffix_windows is None:
                raise ValueError("Cannot cover sequence suffix with fixed windows")

    if not turn_blocks:
        windows = _fixed_linear_fill(
            0,
            frame_count,
            linear_size,
            min_overlap,
            max_overlap,
        )
    else:
        first_start = turn_blocks[0][0]["start"]
        if first_start == 0:
            windows = list(turn_blocks[0])
        else:
            windows = list(prefix_windows)
            windows.extend(turn_blocks[0])

        for left_block, right_block in zip(turn_blocks, turn_blocks[1:]):
            direct_overlap = left_block[-1]["end"] - right_block[0]["start"]
            if direct_overlap < min_overlap:
                windows.extend(
                    _fixed_linear_fill(
                        left_block[-1]["end"] - min_overlap,
                        right_block[0]["start"] + min_overlap,
                        linear_size,
                        min_overlap,
                        max_overlap,
                    )
                )
            windows.extend(right_block)

        last_end = turn_blocks[-1][-1]["end"]
        if last_end < frame_count:
            windows.extend(suffix_windows)

    for chunk_id, chunk in enumerate(windows):
        chunk["id"] = chunk_id
        chunk["size"] = chunk["end"] - chunk["start"]

    if windows[0]["start"] != 0 or windows[-1]["end"] != frame_count:
        raise RuntimeError("Fixed turn-aware windows do not cover the sequence")
    covered = np.zeros(frame_count, dtype=bool)
    for chunk in windows:
        expected = turn_size if chunk["kind"] == "turn_centered" else linear_size
        if chunk["size"] != expected:
            raise RuntimeError(f"Expected fixed size {expected}, got {chunk}")
        covered[chunk["start"]:chunk["end"]] = True
    if not np.all(covered):
        raise RuntimeError("Fixed turn-aware windows dropped timestamps")
    for left, right in zip(windows, windows[1:]):
        overlap = left["end"] - right["start"]
        if not min_overlap <= overlap <= max_overlap:
            raise RuntimeError(
                f"Chunk overlap {overlap} outside {min_overlap}..{max_overlap}"
            )
    for turn_start, turn_end in raw_turn_intervals:
        for frame in range(turn_start, turn_end):
            if not any(
                chunk["kind"] == "turn_centered"
                and chunk["start"] <= frame < chunk["end"]
                for chunk in windows
            ):
                raise RuntimeError(f"TURN frame {frame} lacks TURN chunk coverage")
    return windows


def save_motion_profile(path, profile, stems=None):
    stems = list(stems) if stems is not None else [str(i) for i in range(len(profile.states))]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("timestamp,stem,predicted_state,turn_score,parallax,matches,inlier_ratio\n")
        for index, state in enumerate(profile.states):
            handle.write(
                f"{index},{stems[index]},{state},{profile.turn_score[index]:.8g},"
                f"{profile.parallax[index]:.8g},{int(profile.matches[index])},"
                f"{profile.inlier_ratio[index]:.8g}\n"
            )


def save_chunk_plan(path, core_chunks, inference_ranges):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            "chunk_id,core_start,core_end_exclusive,core_timestamps,"
            "inference_start,inference_end_exclusive,inference_timestamps,kind,turn_centers\n"
        )
        for chunk, (infer_start, infer_end) in zip(core_chunks, inference_ranges):
            centers = "|".join(str(value) for value in chunk["turn_centers"])
            handle.write(
                f"{chunk['id']},{chunk['start']},{chunk['end']},{chunk['size']},"
                f"{infer_start},{infer_end},{infer_end - infer_start},"
                f"{chunk['kind']},{centers}\n"
            )
