import json
import os

import numpy as np
import torch

from rig_aware.config import get_rig_aware_config
from rig_aware.data import build_rig_aware_data
from rig_aware.model import RigAwareJointModel


def _select_device(cfg):
    requested = cfg.get("device", "cuda")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _write_outputs(output_dir, data, export, history):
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

    final = history[-1] if history else {}
    diagnostics = {
        "final": final,
        "num_camera_pose_observations": int(len(data.obs_chunk)),
        "num_pairwise_point_edges": int(len(data.point_chunk_a)),
        "num_reprojection_observations": int(len(data.reproj_chunk)),
        "camera_order": data.camera_order,
        "reference_camera": data.reference_camera,
    }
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
    print(
        "[RigAware] Joint optimization: "
        f"{len(data.obs_chunk)} pose obs, {len(data.point_chunk_a)} point edges, "
        f"{len(data.reproj_chunk)} reproj obs, device={device}"
    )

    for itr in range(max_iterations):
        optimizer.zero_grad(set_to_none=True)
        losses = model()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        row = {key: float(value.detach().cpu()) for key, value in losses.items()}
        row["iteration"] = itr
        history.append(row)
        if itr == 0 or (itr + 1) % print_every == 0 or itr == max_iterations - 1:
            print(
                "[RigAware] "
                f"iter={itr + 1}/{max_iterations} total={row['total']:.6g} "
                f"rig_pos_rmse={row['rig_position_rmse']:.6g} "
                f"rig_rot_rmse={row['rig_rotation_rmse']:.6g} "
                f"point_rmse={row['point_rmse']:.6g} "
                f"reproj_rmse={row['reprojection_rmse']:.6g}"
            )

    export = model.export_numpy()
    _write_outputs(runner.output_dir, data, export, history)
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

