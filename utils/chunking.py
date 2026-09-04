"""Chunk-index construction helpers shared by the multiview runners."""


VALID_OVERLAP_MODES = {"continuous", "non_continuous"}


def normalize_overlap_mode(value):
    mode = str(value or "continuous").strip().lower().replace("-", "_")
    if mode == "noncontinuous":
        mode = "non_continuous"
    if mode not in VALID_OVERLAP_MODES:
        raise ValueError(
            f"Unknown overlap_mode={value!r}; expected one of {sorted(VALID_OVERLAP_MODES)}"
        )
    return mode


def _evenly_spaced(values, count):
    """Choose ``count`` ordered values while covering the available span."""
    if count <= 0:
        return []
    if count >= len(values):
        return list(values)
    if count == 1:
        return [values[len(values) // 2]]
    positions = [round(idx * (len(values) - 1) / (count - 1)) for idx in range(count)]
    return [values[position] for position in positions]


def _hybrid_sparse_anchors(previous, overlap):
    """Mix wide-baseline anchors with a short, contiguous boundary tail.

    The first quarter of the non-boundary candidates is skipped when possible.
    This prevents a very old anchor from being carried through every rolling
    chunk while retaining a broad temporal baseline for Sim(3) estimation.
    """
    if overlap <= 0:
        return []
    if len(previous) < overlap:
        raise ValueError("previous chunk is too short to provide overlap anchors")

    boundary_count = max(1, overlap // 2)
    boundary = list(previous[-boundary_count:])
    wide_count = overlap - boundary_count
    pool = list(previous[:-boundary_count])
    if wide_count:
        forward_pool = pool[len(pool) // 4:]
        if len(forward_pool) < wide_count:
            forward_pool = pool
        wide = _evenly_spaced(forward_pool, wide_count)
    else:
        wide = []
    return sorted(wide + boundary)


def build_timestep_chunks(total, size, overlap, mode="continuous", dilation=2):
    """Return ordered global timestep indices for every chunk.

    ``non_continuous`` uses rolling hybrid overlap: half of the shared frames
    cover a broad part of the preceding chunk and half stay near its temporal
    boundary.  Every chunk then appends ``size - overlap`` new contiguous
    frames.  This keeps one chronological alignment chain instead of splitting
    the sequence into even/odd streams.
    """
    mode = normalize_overlap_mode(mode)
    if total <= 0:
        return []
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk size")
    if total <= size:
        return [list(range(total))]

    if mode == "continuous":
        step = size - overlap
        return [
            list(range(start, min(start + size, total)))
            for start in range(0, total - overlap, step)
        ]

    if dilation < 1:
        raise ValueError("dilation must be at least 1")

    step = size - overlap
    chunks = [list(range(min(size, total)))]
    next_new = size
    while next_new < total:
        anchors = _hybrid_sparse_anchors(chunks[-1], overlap)
        new_frames = list(range(next_new, min(next_new + step, total)))
        chunks.append(sorted(anchors + new_frames))
        next_new += step
    return chunks


def shared_local_indices(indices_a, indices_b, limit=None):
    """Return matching local indices, optionally sampled evenly by identity order."""
    local_b = {global_idx: idx for idx, global_idx in enumerate(indices_b)}
    pairs = [(idx_a, local_b[value]) for idx_a, value in enumerate(indices_a) if value in local_b]
    if limit is None or limit >= len(pairs):
        return [a for a, _ in pairs], [b for _, b in pairs]
    if limit <= 0:
        return [], []
    if limit == 1:
        chosen = [len(pairs) // 2]
    else:
        chosen = [round(idx * (len(pairs) - 1) / (limit - 1)) for idx in range(limit)]
    selected = [pairs[idx] for idx in chosen]
    return [a for a, _ in selected], [b for _, b in selected]
