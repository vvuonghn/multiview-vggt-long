import json
import os
from copy import deepcopy

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rig_aware.config import get_rig_aware_config
from rig_aware.data import build_rig_aware_data
from rig_aware.model import RigAwareJointModel


def _select_device(cfg):
    requested = cfg.get("device", "cuda")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _evaluate_metrics(model):
    with torch.no_grad():
        return {key: float(value.detach().cpu()) for key, value in model().items()}


def _transform_diagnostics(export, data):
    scale_delta = export["chunk_scale"] - np.exp(data.log_scale_init)
    rotation_delta = export["chunk_rotation"] @ np.transpose(
        Rotation.from_rotvec(data.chunk_rotvec_init).as_matrix(), (0, 2, 1)
    )
    rotation_delta_deg = np.rad2deg(Rotation.from_matrix(rotation_delta).magnitude())
    translation_delta = export["chunk_translation"] - data.chunk_translation_init
    return {
        "max_abs_scale_delta": float(np.max(np.abs(scale_delta))) if scale_delta.size else 0.0,
        "max_rotation_delta_deg": float(np.max(rotation_delta_deg)) if rotation_delta_deg.size else 0.0,
        "max_translation_delta": float(np.max(np.linalg.norm(translation_delta, axis=-1))) if translation_delta.size else 0.0,
    }


def _write_outputs(output_dir, data, export, history, diagnostics):
    out_dir = os.path.join(output_dir, "rig_aware")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(
        os.path.join(out_dir, "optimized_alignment.npz"),
        camera_order=np.asarray(data.camera_order),
        reference_camera=np.asarray(data.reference_camera),
        time_values=data.time_values,
        **export,
    )

    scales = export["chunk_scale"]
    rotations = export["chunk_rotation"]
    translations = export["chunk_translation"]
    with open(os.path.join(out_dir, "chunk_sim3.txt"), "w") as f:
        for idx, (scale, rotation, translation) in enumerate(zip(scales, rotations, translations)):
            vals = [scale] + rotation.reshape(-1).tolist() + translation.reshape(-1).tolist()
            f.write(str(idx) + " " + " ".join(str(float(v)) for v in vals) + "\n")

    with open(os.path.join(out_dir, "loss_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(out_dir, "diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)


def optimize_rig_aware_from_runner(runner, sequential_sim3):
    cfg = get_rig_aware_config(runner.config)
    if not cfg.get("enable", False):
        return None

    data = build_rig_aware_data(runner, sequential_sim3, cfg)
    device = _select_device(cfg)
    model = RigAwareJointModel(data, cfg, device=device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))

    history = []
    max_iterations = int(cfg["max_iterations"])
    print_every = int(cfg.get("print_every", 25))
    init_metrics = _evaluate_metrics(model)
    best_metrics = deepcopy(init_metrics)
    best_total = init_metrics["total"]
    best_iteration = -1
    best_state = deepcopy(model.state_dict())
    print(
        "[RigAware] Joint optimization: "
        f"{len(data.obs_chunk)} pose obs, {len(data.point_chunk_a)} point edges, "
        f"{len(data.reproj_chunk)} reproj obs, {len(data.loop_chunk_a)} loop edges, device={device}"
    )
    print(
        "[RigAware] init "
        f"total={init_metrics['total']:.6g} "
        f"loop_trans_rmse={init_metrics.get('loop_translation_rmse', 0.0):.6g} "
        f"loop_rot_rmse={init_metrics.get('loop_rotation_rmse', 0.0):.6g} "
        f"loop_scale_rmse={init_metrics.get('loop_scale_rmse', 0.0):.6g}"
    )

    for itr in range(max_iterations):
        optimizer.zero_grad(set_to_none=True)
        losses = model()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        row = _evaluate_metrics(model)
        row["iteration"] = itr
        history.append(row)
        if row["total"] < best_total:
            best_total = row["total"]
            best_metrics = deepcopy(row)
            best_iteration = itr
            best_state = deepcopy(model.state_dict())
        if itr == 0 or (itr + 1) % print_every == 0 or itr == max_iterations - 1:
            print(
                "[RigAware] "
                f"iter={itr + 1}/{max_iterations} total={row['total']:.6g} "
                f"rig_pos_rmse={row['rig_position_rmse']:.6g} "
                f"rig_rot_rmse={row['rig_rotation_rmse']:.6g} "
                f"point_rmse={row['point_rmse']:.6g} "
                f"loop_trans_rmse={row.get('loop_translation_rmse', 0.0):.6g} "
                f"loop_rot_rmse={row.get('loop_rotation_rmse', 0.0):.6g} "
                f"reproj_rmse={row['reprojection_rmse']:.6g}"
            )

    model.load_state_dict(best_state)
    export = model.export_numpy()
    final_metrics = _evaluate_metrics(model)
    diagnostics = {
        "init": init_metrics,
        "best": best_metrics,
        "final": final_metrics,
        "best_iteration": int(best_iteration),
        "transform_delta": _transform_diagnostics(export, data),
        "num_camera_pose_observations": int(len(data.obs_chunk)),
        "num_pairwise_point_edges": int(len(data.point_chunk_a)),
        "num_reprojection_observations": int(len(data.reproj_chunk)),
        "num_loop_constraints": int(len(data.loop_chunk_a)),
        "camera_order": data.camera_order,
        "reference_camera": data.reference_camera,
    }
    _write_outputs(runner.output_dir, data, export, history, diagnostics)
    absolute_sim3 = [
        (float(s), r.astype(np.float64), t.astype(np.float64))
        for s, r, t in zip(export["chunk_scale"], export["chunk_rotation"], export["chunk_translation"])
    ]
    return {
        "absolute_sim3": absolute_sim3,
        "data": data,
        "export": export,
        "history": history,
    }
