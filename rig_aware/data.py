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


def _sample_point_edges(chunk_a, chunk_b, local_a, local_b, max_edges, seed):
    data_a = chunk_a["data"]
    data_b = chunk_b["data"]
    points_a = data_a["world_points"][local_a]
    points_b = data_b["world_points"][local_b]
    conf_a = data_a["world_points_conf"][local_a]
    conf_b = data_b["world_points_conf"][local_b]

    valid = np.isfinite(points_a).all(axis=-1) & np.isfinite(points_b).all(axis=-1)
    valid &= conf_a > 0
    valid &= conf_b > 0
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
    return (
        np.full(len(idx), chunk_a["idx"], dtype=np.int64),
        np.full(len(idx), chunk_b["idx"], dtype=np.int64),
        points_a[frame_idx, y_idx, x_idx].astype(np.float64),
        points_b[frame_idx, y_idx, x_idx].astype(np.float64),
        weights,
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
                }
            )

    chunk_count = len(chunks)
    camera_count = len(camera_order)
    time_count = len(time_values)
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
        # Match the trajectory materialization policy used by the Sim(3)
        # baseline: an overlapping global frame is overwritten by the newest
        # chunk.  Starting the body latent from an all-camera/all-chunk median
        # changes the trajectory before optimization and can make ATE worse
        # even when the learned correction itself is tiny.
        reference_observations = [
            obs
            for obs in observations
            if obs["time_idx"] == time_idx and obs["camera_idx"] == ref_idx
        ]
        if reference_observations:
            reference = max(reference_observations, key=lambda obs: obs["chunk_idx"])
            re = extr_r[ref_idx]
            te = extr_t[ref_idx]
            rb = reference["global_rotation_init"] @ re.T
            cb = reference["global_center_init"] - rb @ te
            body_rs.append(rb)
            body_cs.append(cb)
            continue

        cand_r, cand_c = [], []
        for obs in observations:
            if obs["time_idx"] != time_idx:
                continue
            re = extr_r[obs["camera_idx"]]
            te = extr_t[obs["camera_idx"]]
            rb = obs["global_rotation_init"] @ re.T
            cb = obs["global_center_init"] - rb @ te
            cand_r.append(rb)
            cand_c.append(cb)
        body_rs.append(_rotation_average(cand_r))
        body_cs.append(np.median(np.stack(cand_c, axis=0), axis=0) if cand_c else np.zeros(3, dtype=np.float64))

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
    else:
        point_chunk_a = np.empty(0, dtype=np.int64)
        point_chunk_b = np.empty(0, dtype=np.int64)
        point_a = np.empty((0, 3), dtype=np.float64)
        point_b = np.empty((0, 3), dtype=np.float64)
        point_weight = np.empty(0, dtype=np.float64)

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
    )
