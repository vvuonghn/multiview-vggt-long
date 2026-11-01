import os
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from loop_utils.sim3utils import accumulate_sim3_transforms


@dataclass
class RigAwareData:
    chunk_ranges: list
    camera_order: list
    reference_camera: str
    time_values: np.ndarray
    obs_chunk: np.ndarray
    obs_time: np.ndarray
    obs_camera: np.ndarray
    obs_rotation: np.ndarray
    obs_center: np.ndarray
    rig_rel_chunk: np.ndarray
    rig_rel_camera: np.ndarray
    rig_rel_ref_rotation: np.ndarray
    rig_rel_ref_center: np.ndarray
    rig_rel_cam_rotation: np.ndarray
    rig_rel_cam_center: np.ndarray
    point_chunk_a: np.ndarray
    point_chunk_b: np.ndarray
    point_a: np.ndarray
    point_b: np.ndarray
    point_weight: np.ndarray
    scale_anchor_chunk_a: np.ndarray
    scale_anchor_chunk_b: np.ndarray
    scale_anchor_log_ratio: np.ndarray
    scale_anchor_weight: np.ndarray
    pairwise_chunk_a: np.ndarray
    pairwise_chunk_b: np.ndarray
    pairwise_log_scale: np.ndarray
    pairwise_rotation: np.ndarray
    pairwise_translation: np.ndarray
    reproj_chunk: np.ndarray
    reproj_time: np.ndarray
    reproj_camera: np.ndarray
    reproj_point: np.ndarray
    reproj_pixel: np.ndarray
    loop_chunk_a: np.ndarray
    loop_chunk_b: np.ndarray
    loop_log_scale: np.ndarray
    loop_rotvec: np.ndarray
    loop_translation: np.ndarray
    intrinsic_init: np.ndarray
    log_scale_init: np.ndarray
    chunk_rotvec_init: np.ndarray
    chunk_translation_init: np.ndarray
    body_rotvec_init: np.ndarray
    body_center_init: np.ndarray
    extrinsic_rotvec_init: np.ndarray
    extrinsic_translation_init: np.ndarray
    pose_graph_time_a: np.ndarray
    pose_graph_time_b: np.ndarray
    pose_graph_rotation: np.ndarray
    pose_graph_translation: np.ndarray
    pose_graph_weight: np.ndarray
    visual_rotation_time_a: np.ndarray
    visual_rotation_time_b: np.ndarray
    visual_rotation: np.ndarray
    visual_rotation_weight: np.ndarray
    visual_rotation_diagnostics: dict
    visual_translation_time_a: np.ndarray
    visual_translation_time_b: np.ndarray
    visual_translation_direction: np.ndarray
    visual_translation_weight: np.ndarray
    visual_translation_reliability: float
    visual_translation_diagnostics: dict


def _rotation_average(rotations):
    if len(rotations) == 0:
        return np.eye(3, dtype=np.float64)
    mat = np.mean(np.asarray(rotations, dtype=np.float64), axis=0)
    u, _, vt = np.linalg.svd(mat)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1.0
        out = u @ vt
    return out


def _weighted_rotation_average(rotations, weights):
    """Project a weighted matrix average back to SO(3)."""
    rotations = np.asarray(rotations, dtype=np.float64)
    if len(rotations) == 0:
        return np.eye(3, dtype=np.float64)
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    mat = np.einsum("n,nij->ij", weights, rotations) / np.sum(weights)
    u, _, vt = np.linalg.svd(mat)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1.0
        out = u @ vt
    return out


def _gate_visual_translation_edges(
    translation,
    body_rotations,
    body_centers,
    cfg,
):
    """Calibrate visual translation support and suppress inconsistent edges.

    The reference direction comes only from the frozen reconstruction used to
    initialize the optimizer. It is deliberately a soft, per-delta robust
    gate: consistent visual measurements can still adjust the trajectory, but
    a high essential-matrix inlier count cannot overwhelm the pose prior when
    parallax is degenerate.
    """
    time_a, time_b, directions, raw_weights = translation
    time_a = np.asarray(time_a, dtype=np.int64)
    time_b = np.asarray(time_b, dtype=np.int64)
    directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    raw_weights = np.asarray(raw_weights, dtype=np.float64)
    gate_enabled = bool(cfg.get("prior_consistency_gate", True))
    if len(time_a) == 0:
        return (*translation, {"enabled": gate_enabled, "num_edges": 0})

    body_rotations = np.asarray(body_rotations, dtype=np.float64)
    body_centers = np.asarray(body_centers, dtype=np.float64)
    prior_world = body_centers[time_b] - body_centers[time_a]
    prior_body = np.einsum(
        "nij,nj->ni", body_rotations[time_a].transpose(0, 2, 1), prior_world
    )
    prior_norm = np.linalg.norm(prior_body, axis=-1)
    direction_norm = np.linalg.norm(directions, axis=-1)
    valid = (
        np.isfinite(prior_body).all(axis=-1)
        & np.isfinite(directions).all(axis=-1)
        & np.isfinite(raw_weights)
        & (prior_norm > 1e-8)
        & (direction_norm > 1e-8)
        & (raw_weights > 0.0)
    )
    time_a, time_b = time_a[valid], time_b[valid]
    directions, raw_weights = directions[valid], raw_weights[valid]
    prior_body, prior_norm = prior_body[valid], prior_norm[valid]
    direction_norm = direction_norm[valid]
    if len(time_a) == 0:
        empty = (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
        return (*empty, {"enabled": gate_enabled, "num_edges": 0})

    directions = directions / direction_norm[:, None]
    prior_direction = prior_body / prior_norm[:, None]
    angular_residual = np.arccos(
        np.clip(np.sum(directions * prior_direction, axis=-1), -1.0, 1.0)
    )
    deltas = time_b - time_a
    clip = cfg.get("support_clip", [0.25, 2.0])
    clip_min, clip_max = float(clip[0]), float(clip[1])
    final_weights = np.empty_like(raw_weights)
    ungated_weights = np.empty_like(raw_weights)
    diagnostics_by_delta = {}

    for delta in sorted(set(deltas.tolist())):
        select = deltas == delta
        residual = angular_residual[select]
        support = raw_weights[select]
        support_median = max(float(np.median(support)), 1e-12)
        calibrated_support = np.clip(support / support_median, clip_min, clip_max)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        robust_scale = max(
            1.4826 * mad,
            float(np.percentile(residual, 75)) / 1.349,
            np.deg2rad(0.5),
        )
        gate = (
            1.0 / (1.0 + (residual / robust_scale) ** 2)
            if gate_enabled
            else np.ones_like(residual)
        )
        ungated_weights[select] = calibrated_support / np.sqrt(float(delta))
        final_weights[select] = ungated_weights[select] * gate
        diagnostics_by_delta[str(int(delta))] = {
            "count": int(np.sum(select)),
            "residual_median_deg": float(np.rad2deg(median)),
            "residual_p90_deg": float(np.rad2deg(np.percentile(residual, 90))),
            "residual_max_deg": float(np.rad2deg(np.max(residual))),
            "robust_scale_deg": float(np.rad2deg(robust_scale)),
            "gate_below_0p1": int(np.sum(gate < 0.1)),
        }

    reliability = float(
        np.sum(final_weights) / max(float(np.sum(ungated_weights)), 1e-12)
    )
    diagnostics = {
        "enabled": gate_enabled,
        "num_edges": int(len(time_a)),
        "num_invalid_edges": int(np.sum(~valid)),
        "support_clip": [clip_min, clip_max],
        "by_delta": diagnostics_by_delta,
        "weight_min": float(np.min(final_weights)),
        "weight_median": float(np.median(final_weights)),
        "weight_max": float(np.max(final_weights)),
        "reliability": reliability,
    }
    return time_a, time_b, directions, final_weights, diagnostics


def _robust_pose_average(
    rotations,
    centers,
    weights=None,
    rotation_sigma=0.10,
    translation_sigma=0.50,
    iterations=5,
):
    """IRLS consensus pose used for multi-camera body initialization."""
    rotations = np.asarray(rotations, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if len(rotations) == 0:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), np.empty(0)
    base = np.ones(len(rotations), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    base = np.maximum(base, 1e-6)
    current_weights = base.copy()
    rotation = _weighted_rotation_average(rotations, current_weights)
    center = np.average(centers, axis=0, weights=current_weights)
    for _ in range(max(int(iterations), 1)):
        rotation_residual = Rotation.from_matrix(rotation.T[None] @ rotations).magnitude()
        translation_residual = np.linalg.norm(centers - center, axis=-1)
        normalized_sq = (
            (rotation_residual / max(float(rotation_sigma), 1e-6)) ** 2
            + (translation_residual / max(float(translation_sigma), 1e-6)) ** 2
        )
        current_weights = base / (1.0 + normalized_sq)
        if np.sum(current_weights) <= 1e-12:
            current_weights = base.copy()
        rotation = _weighted_rotation_average(rotations, current_weights)
        center = np.average(centers, axis=0, weights=current_weights)
    return rotation, center, current_weights


def _observation_confidence(data, local_idx):
    confidence = data.get("world_points_conf")
    if confidence is None or local_idx >= len(confidence):
        return 1.0
    values = np.asarray(confidence[local_idx], dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return 1e-3
    return max(float(np.median(values)), 1e-3)


def _body_pose_candidate(observation, extrinsic_rotation, extrinsic_translation):
    re = extrinsic_rotation[observation["camera_idx"]]
    te = extrinsic_translation[observation["camera_idx"]]
    rotation = observation["global_rotation_init"] @ re.T
    center = observation["global_center_init"] - rotation @ te
    return rotation, center


def _build_pose_graph_edges(observations, extrinsic_rotation, extrinsic_translation, cfg):
    """Build robust relative SE(3) measurements from independent camera tracks."""
    deltas = sorted({int(v) for v in cfg.get("pose_graph_deltas", [1, 5, 10, 20]) if int(v) > 0})
    grouped_tracks = {}
    for observation in observations:
        grouped_tracks.setdefault(
            (observation["chunk_idx"], observation["camera_idx"]), {}
        )[observation["time_idx"]] = observation

    candidates = {}
    for track in grouped_tracks.values():
        for time_a, observation_a in track.items():
            for delta in deltas:
                time_b = time_a + delta
                observation_b = track.get(time_b)
                if observation_b is None:
                    continue
                rotation_a, center_a = _body_pose_candidate(
                    observation_a, extrinsic_rotation, extrinsic_translation
                )
                rotation_b, center_b = _body_pose_candidate(
                    observation_b, extrinsic_rotation, extrinsic_translation
                )
                candidates.setdefault((time_a, time_b), []).append(
                    (
                        rotation_a.T @ rotation_b,
                        rotation_a.T @ (center_b - center_a),
                        np.sqrt(observation_a.get("confidence", 1.0) * observation_b.get("confidence", 1.0)),
                    )
                )

    output = []
    for (time_a, time_b), measurements in sorted(candidates.items()):
        rotations = np.stack([value[0] for value in measurements])
        translations = np.stack([value[1] for value in measurements])
        weights = np.asarray([value[2] for value in measurements], dtype=np.float64)
        delta_scale = float(time_b - time_a) ** 0.5
        rotation, translation, robust_weights = _robust_pose_average(
            rotations,
            translations,
            weights,
            float(cfg.get("pose_graph_consensus_rotation_sigma", 0.05)) * delta_scale,
            float(cfg.get("pose_graph_consensus_translation_sigma", 0.25)) * delta_scale,
            int(cfg.get("robust_init_iterations", 5)),
        )
        agreement = float(np.sum(robust_weights) / (np.sum(weights) + 1e-12))
        support = min(1.0, len(measurements) / max(float(cfg.get("pose_graph_full_support", 3)), 1.0))
        output.append((time_a, time_b, rotation, translation, max(float(np.mean(weights)) * agreement * support, 1e-4)))

    if not output:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    edge_weight = np.asarray([value[4] for value in output], dtype=np.float64)
    edge_weight /= np.mean(edge_weight) + 1e-12
    return (
        np.asarray([value[0] for value in output], dtype=np.int64),
        np.asarray([value[1] for value in output], dtype=np.int64),
        np.stack([value[2] for value in output]),
        np.stack([value[3] for value in output]),
        edge_weight,
    )


def _median_intrinsics(observations, camera_count):
    intrinsics = np.tile(np.eye(3, dtype=np.float64), (camera_count, 1, 1))
    for cam_idx in range(camera_count):
        vals = [obs["intrinsic"] for obs in observations if obs["camera_idx"] == cam_idx and obs["intrinsic"] is not None]
        if vals:
            intrinsics[cam_idx] = np.median(np.stack(vals, axis=0), axis=0)
    return intrinsics


def _absolute_sim3_from_sequential(sequential, chunk_count):
    absolute = [(1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
    if chunk_count <= 1:
        return absolute
    accumulated = accumulate_sim3_transforms(sequential)
    for s, r, t in accumulated:
        absolute.append((float(s), np.asarray(r, dtype=np.float64), np.asarray(t, dtype=np.float64)))
    return absolute


def _build_relative_rig_edges(observations, reference_camera_idx):
    by_key = {
        (obs["chunk_idx"], obs["time_idx"], obs["camera_idx"]): obs
        for obs in observations
    }
    edges = []
    for obs in observations:
        if obs["camera_idx"] == reference_camera_idx:
            continue
        ref = by_key.get((obs["chunk_idx"], obs["time_idx"], reference_camera_idx))
        if ref is not None:
            edges.append((ref, obs))

    if not edges:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )

    return (
        np.asarray([ref["chunk_idx"] for ref, _ in edges], dtype=np.int64),
        np.asarray([cam["camera_idx"] for _, cam in edges], dtype=np.int64),
        np.stack([ref["rotation"] for ref, _ in edges], axis=0),
        np.stack([ref["center"] for ref, _ in edges], axis=0),
        np.stack([cam["rotation"] for _, cam in edges], axis=0),
        np.stack([cam["center"] for _, cam in edges], axis=0),
    )


def _sample_point_edges(
    chunk_a, chunk_b, local_a, local_b, max_edges, seed,
    confidence_percentile=None,
):
    data_a = chunk_a["data"]
    data_b = chunk_b["data"]
    points_a = data_a["world_points"][local_a]
    points_b = data_b["world_points"][local_b]
    conf_a = data_a["world_points_conf"][local_a]
    conf_b = data_b["world_points_conf"][local_b]

    valid = np.isfinite(points_a).all(axis=-1) & np.isfinite(points_b).all(axis=-1)
    valid &= conf_a > 0
    valid &= conf_b > 0
    if confidence_percentile is not None:
        percentile = float(confidence_percentile)
        if percentile <= 1.0:
            percentile *= 100.0
        valid_a = conf_a[np.isfinite(conf_a) & (conf_a > 0)]
        valid_b = conf_b[np.isfinite(conf_b) & (conf_b > 0)]
        if valid_a.size and valid_b.size:
            threshold = min(
                float(np.percentile(valid_a, percentile)),
                float(np.percentile(valid_b, percentile)),
            )
            valid &= conf_a > threshold
            valid &= conf_b > threshold
    if data_a.get("mask") is not None and data_b.get("mask") is not None:
        mask_a = np.asarray(data_a["mask"])[local_a].squeeze().astype(bool)
        mask_b = np.asarray(data_b["mask"])[local_b].squeeze().astype(bool)
        valid &= mask_a & mask_b

    idx = np.argwhere(valid)
    if len(idx) == 0:
        return None

    weights = np.sqrt(conf_a[valid] * conf_b[valid]).astype(np.float64)
    if max_edges > 0 and len(idx) > max_edges:
        rng = np.random.default_rng(seed)
        prob = weights / np.sum(weights)
        keep = rng.choice(len(idx), size=max_edges, replace=False, p=prob)
        idx = idx[keep]
        weights = weights[keep]

    frame_idx, y_idx, x_idx = idx[:, 0], idx[:, 1], idx[:, 2]
    sampled_a = points_a[frame_idx, y_idx, x_idx].astype(np.float64)
    sampled_b = points_b[frame_idx, y_idx, x_idx].astype(np.float64)

    # Depth is measured in each predicted camera frame.  Euclidean distance
    # from the local camera center is invariant to the local camera rotation,
    # so no convention-dependent world-to-camera conversion is required.
    centers_a = np.asarray(data_a["extrinsic"], dtype=np.float64)[local_a, :3, 3]
    centers_b = np.asarray(data_b["extrinsic"], dtype=np.float64)[local_b, :3, 3]
    depth_a = np.linalg.norm(sampled_a - centers_a[frame_idx], axis=-1)
    depth_b = np.linalg.norm(sampled_b - centers_b[frame_idx], axis=-1)
    valid_depth = (
        np.isfinite(depth_a)
        & np.isfinite(depth_b)
        & (depth_a > 1e-6)
        & (depth_b > 1e-6)
    )
    if np.any(valid_depth):
        log_ratios = np.log(depth_a[valid_depth]) - np.log(depth_b[valid_depth])
        ratio_weights = weights[valid_depth]
        order = np.argsort(log_ratios)
        cumulative = np.cumsum(ratio_weights[order])
        # Use a weighted median so a small moving foreground region cannot set
        # the scale shared by the complete overlap.
        sorted_ratios = log_ratios[order]
        log_depth_ratio = float(sorted_ratios[np.searchsorted(cumulative, 0.5 * cumulative[-1])])
        scale_support = float(np.sum(ratio_weights))
    else:
        log_depth_ratio = np.nan
        scale_support = 0.0
    return (
        np.full(len(idx), chunk_a["idx"], dtype=np.int64),
        np.full(len(idx), chunk_b["idx"], dtype=np.int64),
        sampled_a,
        sampled_b,
        weights,
        log_depth_ratio,
        scale_support,
    )


def _sample_reprojection_points(chunks, img_meta, camera_to_idx, time_to_idx, max_per_frame, seed):
    if max_per_frame <= 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
        )

    rng = np.random.default_rng(seed)
    out_chunk, out_time, out_cam, out_point, out_pixel = [], [], [], [], []
    for chunk in chunks:
        data = chunk["data"]
        points = np.asarray(data["world_points"])
        conf = np.asarray(data["world_points_conf"])
        frame_count, height, width = conf.shape
        mask = data.get("mask")
        if mask is not None:
            mask = np.asarray(mask).squeeze().astype(bool)
        for local_idx in range(frame_count):
            global_idx = chunk["frame_indices"][local_idx]
            if global_idx >= len(img_meta):
                continue
            meta = img_meta[global_idx]
            valid = np.isfinite(points[local_idx]).all(axis=-1) & (conf[local_idx] > 0)
            if mask is not None:
                valid &= mask[local_idx]
            idx = np.argwhere(valid)
            if len(idx) == 0:
                continue
            sample_count = min(max_per_frame, len(idx))
            conf_vals = conf[local_idx][valid].astype(np.float64)
            prob = conf_vals / np.sum(conf_vals)
            keep = rng.choice(len(idx), size=sample_count, replace=False, p=prob)
            idx = idx[keep]
            y_idx, x_idx = idx[:, 0], idx[:, 1]
            out_chunk.append(np.full(sample_count, chunk["idx"], dtype=np.int64))
            out_time.append(np.full(sample_count, time_to_idx[meta["time_idx"]], dtype=np.int64))
            out_cam.append(np.full(sample_count, camera_to_idx[meta["camera"]], dtype=np.int64))
            out_point.append(points[local_idx, y_idx, x_idx].astype(np.float64))
            out_pixel.append(np.stack([x_idx, y_idx], axis=-1).astype(np.float64))

    if not out_chunk:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
        )
    return (
        np.concatenate(out_chunk),
        np.concatenate(out_time),
        np.concatenate(out_cam),
        np.concatenate(out_point),
        np.concatenate(out_pixel),
    )


def build_rig_aware_data(runner, sequential_sim3, cfg):
    if not getattr(runner, "is_multiview", False):
        raise ValueError("rig-aware alignment requires multiview input metadata")

    camera_order = list(runner.active_camera_order)
    ref_camera = cfg["reference_camera"] or runner.traj_camera or camera_order[0]
    ref_camera = runner._resolve_active_camera(ref_camera) or camera_order[0]
    camera_to_idx = {camera: idx for idx, camera in enumerate(camera_order)}
    time_values = sorted({meta["time_idx"] for meta in runner.img_meta})
    time_to_idx = {time_idx: idx for idx, time_idx in enumerate(time_values)}

    chunks = []
    observations = []
    for chunk_idx, chunk_range in enumerate(runner.chunk_indices):
        path = os.path.join(runner.result_unaligned_dir, f"chunk_{chunk_idx}.npy")
        data = np.load(path, allow_pickle=True).item()
        frame_indices = runner._chunk_image_indices(chunk_idx)
        chunks.append({"idx": chunk_idx, "range": chunk_range, "frame_indices": frame_indices, "data": data})
        extrinsics = np.asarray(data["extrinsic"], dtype=np.float64)
        intrinsics = data.get("intrinsic")
        for local_idx, global_idx in enumerate(frame_indices):
            if global_idx >= len(runner.img_meta):
                continue
            meta = runner.img_meta[global_idx]
            c2w = extrinsics[local_idx]
            observations.append(
                {
                    "chunk_idx": chunk_idx,
                    "time_idx": time_to_idx[meta["time_idx"]],
                    "camera_idx": camera_to_idx[meta["camera"]],
                    "rotation": c2w[:3, :3],
                    "center": c2w[:3, 3],
                    "intrinsic": None if intrinsics is None else np.asarray(intrinsics[local_idx], dtype=np.float64),
                    "confidence": _observation_confidence(data, local_idx),
                }
            )

    chunk_count = len(chunks)
    camera_count = len(camera_order)
    time_count = len(time_values)
    use_identity_overlap_init = (
        cfg.get("optimization_policy") == "overlap_one_stage"
        and not cfg.get("overlap_use_pairwise_sim3_init", False)
    )
    if use_identity_overlap_init:
        # No independently solved Sim(3) is injected. The streaming optimizer
        # propagates x0 from its geometric separator and estimates the new
        # chunk Sim(3) together with body poses and the shared rig.
        absolute_sim3 = [
            (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
            for _ in range(chunk_count)
        ]
    else:
        absolute_sim3 = _absolute_sim3_from_sequential(sequential_sim3, chunk_count)
    log_scale = np.log(np.array([s for s, _, _ in absolute_sim3], dtype=np.float64))
    chunk_rotvec = Rotation.from_matrix(np.stack([r for _, r, _ in absolute_sim3])).as_rotvec()
    chunk_translation = np.stack([t for _, _, t in absolute_sim3], axis=0)

    for obs in observations:
        s, r, t = absolute_sim3[obs["chunk_idx"]]
        obs["global_rotation_init"] = r @ obs["rotation"]
        obs["global_center_init"] = s * (r @ obs["center"]) + t

    ref_idx = camera_to_idx[ref_camera]
    observations_by_key = {
        (obs["chunk_idx"], obs["time_idx"], obs["camera_idx"]): obs
        for obs in observations
    }
    extr_r, extr_t = [], []
    for cam_idx in range(camera_count):
        if cam_idx == ref_idx:
            extr_r.append(np.eye(3, dtype=np.float64))
            extr_t.append(np.zeros(3, dtype=np.float64))
            continue
        rel_rs, rel_ts = [], []
        for cam in observations:
            if cam["camera_idx"] != cam_idx:
                continue
            ref = observations_by_key.get((cam["chunk_idx"], cam["time_idx"], ref_idx))
            if ref is None:
                continue
            rr = ref["global_rotation_init"].T @ cam["global_rotation_init"]
            tt = ref["global_rotation_init"].T @ (cam["global_center_init"] - ref["global_center_init"])
            rel_rs.append(rr)
            rel_ts.append(tt)
        extr_r.append(_rotation_average(rel_rs))
        extr_t.append(np.median(np.stack(rel_ts, axis=0), axis=0) if rel_ts else np.zeros(3, dtype=np.float64))

    body_rs, body_cs = [], []
    for time_idx in range(time_count):
        cand_r, cand_c = [], []
        cand_w = []
        for obs in observations:
            if obs["time_idx"] != time_idx:
                continue
            rb, cb = _body_pose_candidate(obs, extr_r, extr_t)
            cand_r.append(rb)
            cand_c.append(cb)
            cand_w.append(obs["confidence"])
        rb, cb, _ = _robust_pose_average(
            cand_r,
            cand_c,
            cand_w,
            float(cfg.get("robust_init_rotation_sigma", 0.10)),
            float(cfg.get("robust_init_translation_sigma", 0.50)),
            int(cfg.get("robust_init_iterations", 5)),
        )
        if cfg.get("body_rotation_initialization", "robust_multicamera") == "reference_camera":
            reference_observations = [
                obs
                for obs in observations
                if obs["time_idx"] == time_idx and obs["camera_idx"] == ref_idx
            ]
            if reference_observations:
                latest_reference = max(
                    reference_observations, key=lambda obs: obs["chunk_idx"]
                )
                rb, _ = _body_pose_candidate(latest_reference, extr_r, extr_t)
        body_rs.append(rb)
        body_cs.append(cb)

    pose_graph = _build_pose_graph_edges(observations, extr_r, extr_t, cfg)

    visual_cfg = cfg.get("visual_rotation", {})
    if visual_cfg.get("enable", False):
        from pathlib import Path

        from rig_aware.visual_rotation import (
            extract_visual_rotation_edges,
            extract_visual_translation_directions,
        )

        image_root = Path(visual_cfg.get("image_root") or runner.img_dir)
        intrinsic_root = Path(
            visual_cfg.get("intrinsic_root") or image_root.parent / "intrinsic"
        )
        visual_rotation = extract_visual_rotation_edges(
            image_root=image_root,
            intrinsic_root=intrinsic_root,
            camera_order=camera_order,
            rig=np.stack(extr_r),
            deltas=visual_cfg.get("deltas", [1]),
            # The visual estimator derives support from the match population
            # itself; do not expose a dataset-specific inlier-count knob.
            min_inliers=None,
        )
        if float(cfg.get("lambda_visual_translation", 0.0)) > 0.0:
            translation_cfg = cfg.get("visual_translation", {})
            visual_translation = extract_visual_translation_directions(
                image_root=image_root,
                intrinsic_root=intrinsic_root,
                camera_order=camera_order,
                rig=np.stack(extr_r),
                deltas=translation_cfg.get("deltas", [1, 2]),
            )
            visual_translation = _gate_visual_translation_edges(
                visual_translation,
                np.stack(body_rs),
                np.stack(body_cs),
                translation_cfg,
            )
        else:
            visual_translation = (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                {},
            )
    else:
        visual_rotation = (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            {},
        )
        visual_translation = (
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64), {}
        )

    relative_rig = _build_relative_rig_edges(observations, ref_idx)

    edge_parts = []
    for chunk_idx in range(chunk_count - 1):
        local_a, local_b = runner._overlap_local_indices(chunk_idx)
        part = _sample_point_edges(
            chunks[chunk_idx],
            chunks[chunk_idx + 1],
            local_a,
            local_b,
            int(cfg["point_edges_per_pair"]),
            int(cfg["seed"]) + chunk_idx,
            cfg.get("point_confidence_percentile"),
        )
        if part is not None:
            edge_parts.append(part)

    if edge_parts:
        point_chunk_a = np.concatenate([p[0] for p in edge_parts])
        point_chunk_b = np.concatenate([p[1] for p in edge_parts])
        point_a = np.concatenate([p[2] for p in edge_parts], axis=0)
        point_b = np.concatenate([p[3] for p in edge_parts], axis=0)
        point_weight = np.concatenate([p[4] for p in edge_parts])
        point_weight = point_weight / (np.mean(point_weight) + 1e-12)
        valid_scale_parts = [p for p in edge_parts if np.isfinite(p[5]) and p[6] > 0]
        scale_anchor_chunk_a = np.asarray([p[0][0] for p in valid_scale_parts], dtype=np.int64)
        scale_anchor_chunk_b = np.asarray([p[1][0] for p in valid_scale_parts], dtype=np.int64)
        scale_anchor_log_ratio = np.asarray([p[5] for p in valid_scale_parts], dtype=np.float64)
        scale_anchor_weight = np.asarray([p[6] for p in valid_scale_parts], dtype=np.float64)
        if scale_anchor_weight.size:
            scale_anchor_weight /= np.mean(scale_anchor_weight) + 1e-12
    else:
        point_chunk_a = np.empty(0, dtype=np.int64)
        point_chunk_b = np.empty(0, dtype=np.int64)
        point_a = np.empty((0, 3), dtype=np.float64)
        point_b = np.empty((0, 3), dtype=np.float64)
        point_weight = np.empty(0, dtype=np.float64)
        scale_anchor_chunk_a = np.empty(0, dtype=np.int64)
        scale_anchor_chunk_b = np.empty(0, dtype=np.int64)
        scale_anchor_log_ratio = np.empty(0, dtype=np.float64)
        scale_anchor_weight = np.empty(0, dtype=np.float64)

    # Adjacent overlap measurements map chunk B coordinates into chunk A
    # coordinates.  They are observations for the joint objective, not an
    # independently accumulated trajectory or an optimizer initialization.
    pairwise_count = min(len(sequential_sim3), max(chunk_count - 1, 0))
    if pairwise_count:
        pairwise_chunk_a = np.arange(pairwise_count, dtype=np.int64)
        pairwise_chunk_b = pairwise_chunk_a + 1
        pairwise_log_scale = np.log(
            np.asarray([sequential_sim3[idx][0] for idx in range(pairwise_count)], dtype=np.float64)
        )
        pairwise_rotation = np.stack(
            [np.asarray(sequential_sim3[idx][1], dtype=np.float64) for idx in range(pairwise_count)]
        )
        pairwise_translation = np.stack(
            [np.asarray(sequential_sim3[idx][2], dtype=np.float64) for idx in range(pairwise_count)]
        )
    else:
        pairwise_chunk_a = np.empty(0, dtype=np.int64)
        pairwise_chunk_b = np.empty(0, dtype=np.int64)
        pairwise_log_scale = np.empty(0, dtype=np.float64)
        pairwise_rotation = np.empty((0, 3, 3), dtype=np.float64)
        pairwise_translation = np.empty((0, 3), dtype=np.float64)

    reproj = _sample_reprojection_points(
        chunks,
        runner.img_meta,
        camera_to_idx,
        time_to_idx,
        int(cfg["reproj_points_per_frame"]),
        int(cfg["seed"]),
    )

    loop_chunk_a = []
    loop_chunk_b = []
    loop_scales = []
    loop_rotations = []
    loop_translations = []
    for chunk_idx_a, chunk_idx_b, sim3 in getattr(runner, "loop_sim3_list", []):
        if chunk_idx_a < 0 or chunk_idx_b < 0:
            continue
        s_ab, r_ab, t_ab = sim3
        loop_chunk_a.append(int(chunk_idx_a))
        loop_chunk_b.append(int(chunk_idx_b))
        loop_scales.append(float(s_ab))
        loop_rotations.append(np.asarray(r_ab, dtype=np.float64))
        loop_translations.append(np.asarray(t_ab, dtype=np.float64))

    if loop_chunk_a:
        loop_chunk_a = np.asarray(loop_chunk_a, dtype=np.int64)
        loop_chunk_b = np.asarray(loop_chunk_b, dtype=np.int64)
        loop_log_scale = np.log(np.asarray(loop_scales, dtype=np.float64))
        loop_rotvec = Rotation.from_matrix(np.stack(loop_rotations, axis=0)).as_rotvec()
        loop_translation = np.stack(loop_translations, axis=0)
    else:
        loop_chunk_a = np.empty(0, dtype=np.int64)
        loop_chunk_b = np.empty(0, dtype=np.int64)
        loop_log_scale = np.empty(0, dtype=np.float64)
        loop_rotvec = np.empty((0, 3), dtype=np.float64)
        loop_translation = np.empty((0, 3), dtype=np.float64)

    return RigAwareData(
        chunk_ranges=list(runner.chunk_indices),
        camera_order=camera_order,
        reference_camera=ref_camera,
        time_values=np.asarray(time_values),
        obs_chunk=np.asarray([o["chunk_idx"] for o in observations], dtype=np.int64),
        obs_time=np.asarray([o["time_idx"] for o in observations], dtype=np.int64),
        obs_camera=np.asarray([o["camera_idx"] for o in observations], dtype=np.int64),
        obs_rotation=np.stack([o["rotation"] for o in observations], axis=0),
        obs_center=np.stack([o["center"] for o in observations], axis=0),
        rig_rel_chunk=relative_rig[0],
        rig_rel_camera=relative_rig[1],
        rig_rel_ref_rotation=relative_rig[2],
        rig_rel_ref_center=relative_rig[3],
        rig_rel_cam_rotation=relative_rig[4],
        rig_rel_cam_center=relative_rig[5],
        point_chunk_a=point_chunk_a,
        point_chunk_b=point_chunk_b,
        point_a=point_a,
        point_b=point_b,
        point_weight=point_weight,
        scale_anchor_chunk_a=scale_anchor_chunk_a,
        scale_anchor_chunk_b=scale_anchor_chunk_b,
        scale_anchor_log_ratio=scale_anchor_log_ratio,
        scale_anchor_weight=scale_anchor_weight,
        pairwise_chunk_a=pairwise_chunk_a,
        pairwise_chunk_b=pairwise_chunk_b,
        pairwise_log_scale=pairwise_log_scale,
        pairwise_rotation=pairwise_rotation,
        pairwise_translation=pairwise_translation,
        reproj_chunk=reproj[0],
        reproj_time=reproj[1],
        reproj_camera=reproj[2],
        reproj_point=reproj[3],
        reproj_pixel=reproj[4],
        loop_chunk_a=loop_chunk_a,
        loop_chunk_b=loop_chunk_b,
        loop_log_scale=loop_log_scale,
        loop_rotvec=loop_rotvec,
        loop_translation=loop_translation,
        intrinsic_init=_median_intrinsics(observations, camera_count),
        log_scale_init=log_scale,
        chunk_rotvec_init=chunk_rotvec,
        chunk_translation_init=chunk_translation,
        body_rotvec_init=Rotation.from_matrix(np.stack(body_rs)).as_rotvec(),
        body_center_init=np.stack(body_cs, axis=0),
        extrinsic_rotvec_init=Rotation.from_matrix(np.stack(extr_r)).as_rotvec(),
        extrinsic_translation_init=np.stack(extr_t, axis=0),
        pose_graph_time_a=pose_graph[0],
        pose_graph_time_b=pose_graph[1],
        pose_graph_rotation=pose_graph[2],
        pose_graph_translation=pose_graph[3],
        pose_graph_weight=pose_graph[4],
        visual_rotation_time_a=visual_rotation[0],
        visual_rotation_time_b=visual_rotation[1],
        visual_rotation=visual_rotation[2],
        visual_rotation_weight=visual_rotation[3],
        visual_rotation_diagnostics=visual_rotation[4],
        visual_translation_time_a=visual_translation[0],
        visual_translation_time_b=visual_translation[1],
        visual_translation_direction=visual_translation[2],
        visual_translation_weight=visual_translation[3],
        visual_translation_reliability=float(
            visual_translation[4].get("reliability", 1.0)
        ),
        visual_translation_diagnostics=visual_translation[4],
    )
