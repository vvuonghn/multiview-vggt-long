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


def _phase_parameter_groups(model, cfg):
    rotation = [
        model.chunk_rotvec,
        model.body_rotvec,
    ]
    translation = [
        model.chunk_translation,
        model.body_center,
    ]
    joint = list(rotation) + list(translation)
    if cfg.get("optimize_chunk_scale", True):
        joint.append(model.chunk_log_scale)
    if cfg.get("optimize_extrinsic", True) and not cfg.get("freeze_extrinsics_in_joint", False):
        joint.extend([model.extrinsic_rotvec, model.extrinsic_translation])
    if cfg.get("optimize_intrinsic", False):
        joint.extend([model.log_fx, model.log_fy, model.cx, model.cy])
    return {
        "rotation": rotation,
        "visual_rotation": [model.body_rotvec],
        "translation": translation,
        "joint": joint,
    }


def _set_trainable_parameters(model, trainable_params):
    trainable_ids = {id(param) for param in trainable_params}
    for param in model.parameters():
        param.requires_grad_(id(param) in trainable_ids)


def _build_optimizer(trainable_params, learning_rate):
    return torch.optim.Adam(trainable_params, lr=learning_rate)


def _evaluate_metrics(model):
    with torch.no_grad():
        return {key: float(value.detach().cpu()) for key, value in model().items()}


def _transform_diagnostics(export, data):
    scale_delta = export["chunk_scale"] - np.exp(data.log_scale_init)
    log_scale_delta = np.log(np.maximum(export["chunk_scale"], 1e-12)) - data.log_scale_init
    rotation_delta = export["chunk_rotation"] @ np.transpose(
        Rotation.from_rotvec(data.chunk_rotvec_init).as_matrix(), (0, 2, 1)
    )
    rotation_delta_deg = np.rad2deg(Rotation.from_matrix(rotation_delta).magnitude())
    translation_delta = export["chunk_translation"] - data.chunk_translation_init
    body_rotation_delta = export["body_rotation"] @ np.transpose(
        Rotation.from_rotvec(data.body_rotvec_init).as_matrix(), (0, 2, 1)
    )
    body_rotation_delta_deg = np.rad2deg(
        Rotation.from_matrix(body_rotation_delta).magnitude()
    )
    body_translation_delta = np.linalg.norm(
        export["body_center"] - data.body_center_init, axis=-1
    )
    return {
        "max_abs_scale_delta": float(np.max(np.abs(scale_delta))) if scale_delta.size else 0.0,
        "max_abs_log_scale_delta": float(np.max(np.abs(log_scale_delta))) if log_scale_delta.size else 0.0,
        "max_rotation_delta_deg": float(np.max(rotation_delta_deg)) if rotation_delta_deg.size else 0.0,
        "max_translation_delta": float(np.max(np.linalg.norm(translation_delta, axis=-1))) if translation_delta.size else 0.0,
        "mean_body_rotation_delta_deg": float(np.mean(body_rotation_delta_deg)) if body_rotation_delta_deg.size else 0.0,
        "max_body_rotation_delta_deg": float(np.max(body_rotation_delta_deg)) if body_rotation_delta_deg.size else 0.0,
        "mean_body_translation_delta": float(np.mean(body_translation_delta)) if body_translation_delta.size else 0.0,
        "max_body_translation_delta": float(np.max(body_translation_delta)) if body_translation_delta.size else 0.0,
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
    history = []
    max_iterations = int(cfg["max_iterations"])
    print_every = int(cfg.get("print_every", 25))
    staged = bool(cfg.get("staged_optimization", False))
    if staged:
        rotation_iterations = int(round(max_iterations * float(cfg["rotation_iteration_ratio"])))
        translation_iterations = int(round(max_iterations * float(cfg["translation_iteration_ratio"])))
        rotation_iterations = min(max(rotation_iterations, 1), max_iterations)
        translation_iterations = min(
            max(translation_iterations, 1), max_iterations - rotation_iterations
        )
        joint_iterations = max_iterations - rotation_iterations - translation_iterations
    else:
        rotation_iterations = 0
        translation_iterations = 0
        joint_iterations = max_iterations
    fine_learning_rate = float(cfg["learning_rate"]) * float(cfg.get("fine_learning_rate_scale", 0.35))
    init_metrics = _evaluate_metrics(model)
    best_metrics = deepcopy(init_metrics)
    best_total = init_metrics["total"]
    best_iteration = -1
    best_state = deepcopy(model.state_dict())
    print(
        "[RigAware] Joint optimization: "
        f"{len(data.obs_chunk)} pose obs, {len(data.point_chunk_a)} point edges, "
        f"{len(data.rig_rel_chunk)} relative rig edges, {len(data.reproj_chunk)} reproj obs, "
        f"{len(data.loop_chunk_a)} loop edges, {len(data.pose_graph_time_a)} pose-graph edges, "
        f"device={device}"
    )
    print(
        "[RigAware] init "
        f"total={init_metrics['total']:.6g} "
        f"loop_trans_rmse={init_metrics.get('loop_translation_rmse', 0.0):.6g} "
        f"loop_rot_rmse={init_metrics.get('loop_rotation_rmse', 0.0):.6g} "
        f"loop_scale_rmse={init_metrics.get('loop_scale_rmse', 0.0):.6g}"
    )
    rotation_phase = (
        "visual_rotation"
        if cfg.get("visual_rotation", {}).get("enable", False)
        else "rotation"
    )
    policy = cfg.get("optimization_policy", "default")
    if policy == "visual_rotation_only":
        rotation_iterations, translation_iterations, joint_iterations = max_iterations, 0, 0
    elif policy == "visual_fixed_translation":
        joint_iterations = 0
        translation_iterations = max_iterations - rotation_iterations
    phase_specs = [
        (rotation_phase, rotation_iterations, float(cfg["learning_rate"])),
        (
            "translation",
            translation_iterations,
            float(cfg["learning_rate"]) * float(cfg["translation_learning_rate_scale"]),
        ),
        ("joint", joint_iterations, fine_learning_rate),
    ]
    scheduler_patience = int(cfg.get("scheduler_patience", 30))
    scheduler_factor = float(cfg.get("scheduler_factor", 0.5))
    early_stop_patience = int(cfg.get("early_stop_patience", 80))
    param_groups = _phase_parameter_groups(model, cfg)
    global_iteration = 0
    last_best_global_iteration = -1

    for phase_name, phase_iterations, phase_lr in phase_specs:
        if phase_iterations <= 0:
            continue
        trainable_params = [param for param in param_groups[phase_name] if param is not None]
        _set_trainable_parameters(model, trainable_params)
        optimizer = _build_optimizer(trainable_params, phase_lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_factor,
            patience=max(1, scheduler_patience),
            min_lr=phase_lr * 0.1,
        )
        print(
            f"[RigAware] phase={phase_name} iterations={phase_iterations} "
            f"lr={phase_lr:.4g} trainable={len(trainable_params)}"
        )
        phase_best_score = float("inf")
        phase_best_state = deepcopy(model.state_dict())
        phase_best_metrics = _evaluate_metrics(model)

        for phase_itr in range(phase_iterations):
            optimizer.zero_grad(set_to_none=True)
            losses = model()
            objective = (
                model.rotation_objective(losses)
                if phase_name in ("rotation", "visual_rotation")
                else losses["total"]
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=10.0)
            optimizer.step()

            row = _evaluate_metrics(model)
            row["iteration"] = global_iteration
            row["phase"] = phase_name
            history.append(row)
            scheduler.step(
                float(objective.detach().cpu())
                if phase_name in ("rotation", "visual_rotation")
                else row["total"]
            )
            with torch.no_grad():
                evaluated = model()
                phase_score = float(
                    (
                        model.rotation_objective(evaluated)
                        if phase_name in ("rotation", "visual_rotation")
                        else evaluated["total"]
                    ).detach().cpu()
                )
            if phase_score < phase_best_score:
                phase_best_score = phase_score
                phase_best_state = deepcopy(model.state_dict())
                phase_best_metrics = deepcopy(row)
            if row["total"] < best_total:
                best_total = row["total"]
                best_metrics = deepcopy(row)
                best_iteration = global_iteration
                best_state = deepcopy(model.state_dict())
                last_best_global_iteration = global_iteration

            if (
                phase_itr == 0
                or (phase_itr + 1) % print_every == 0
                or phase_itr == phase_iterations - 1
            ):
                current_lr = optimizer.param_groups[0]["lr"]
                print(
                    "[RigAware] "
                    f"phase={phase_name} iter={phase_itr + 1}/{phase_iterations} "
                    f"global={global_iteration + 1}/{max_iterations} lr={current_lr:.4g} "
                    f"total={row['total']:.6g} "
                    f"rig_pos_rmse={row['rig_position_rmse']:.6g} "
                    f"rig_rot_rmse={row['rig_rotation_rmse']:.6g} "
                    f"front_pos_rmse={row['front_position_rmse']:.6g} "
                    f"front_rot_rmse={row['front_rotation_rmse']:.6g} "
                    f"relative_pos_rmse={row['rig_relative_position_rmse']:.6g} "
                    f"relative_rot_rmse={row['rig_relative_rotation_rmse']:.6g} "
                    f"point_rmse={row['point_rmse']:.6g} "
                    f"loop_trans_rmse={row.get('loop_translation_rmse', 0.0):.6g} "
                    f"loop_rot_rmse={row.get('loop_rotation_rmse', 0.0):.6g} "
                    f"velocity_rmse={row.get('velocity_rmse', 0.0):.6g} "
                    f"rot_smooth_rmse={row.get('rotation_smoothness_rmse', 0.0):.6g} "
                    f"scale_smooth_rmse={row.get('scale_smoothness_rmse', 0.0):.6g} "
                    f"rel_local_t={row.get('relative_pose_local_translation_rmse', 0.0):.6g} "
                    f"rel_local_r={row.get('relative_pose_local_rotation_rmse', 0.0):.6g} "
                    f"rel_multi_t={row.get('relative_pose_multiscale_translation_rmse', 0.0):.6g} "
                    f"rel_multi_r={row.get('relative_pose_multiscale_rotation_rmse', 0.0):.6g} "
                    f"graph_t={row.get('pose_graph_translation_rmse', 0.0):.6g} "
                    f"graph_r={row.get('pose_graph_rotation_rmse', 0.0):.6g} "
                    f"visual_r={row.get('visual_rotation_rmse', 0.0):.6g} "
                    f"reproj_rmse={row['reprojection_rmse']:.6g}"
                )

            global_iteration += 1
            if (
                phase_name == "joint"
                and last_best_global_iteration >= 0
                and (global_iteration - last_best_global_iteration) >= early_stop_patience
            ):
                print(
                    f"[RigAware] early stop in phase={phase_name} after "
                    f"{global_iteration - last_best_global_iteration} iterations without improvement"
                )
                phase_iterations = phase_itr + 1
                break

        if cfg.get("restore_phase_best", False):
            # Phase-local selection is essential when a later translation phase
            # must preserve the visual rotation optimum from the previous phase.
            if phase_best_score < float("inf"):
                model.load_state_dict(phase_best_state)
                best_state = deepcopy(phase_best_state)
                best_metrics = deepcopy(phase_best_metrics)
                best_total = best_metrics["total"]
                best_iteration = int(best_metrics["iteration"])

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
        "num_relative_rig_constraints": int(len(data.rig_rel_chunk)),
        "num_pairwise_point_edges": int(len(data.point_chunk_a)),
        "num_reprojection_observations": int(len(data.reproj_chunk)),
        "num_loop_constraints": int(len(data.loop_chunk_a)),
        "num_pose_graph_constraints": int(len(data.pose_graph_time_a)),
        "num_visual_rotation_constraints": int(len(data.visual_rotation_time_a)),
        "num_visual_translation_constraints": int(len(data.visual_translation_time_a)),
        "visual_rotation": data.visual_rotation_diagnostics,
        "visual_translation": data.visual_translation_diagnostics,
        "camera_order": data.camera_order,
        "reference_camera": data.reference_camera,
        "body_initialization": {
            "translation": "confidence_weighted_robust_multicamera_irls",
            "rotation": cfg.get("body_rotation_initialization", "robust_multicamera"),
        },
        "optimize_extrinsic": bool(cfg.get("optimize_extrinsic", True)),
        "optimize_intrinsic": bool(cfg.get("optimize_intrinsic", False)),
        "per_scene_regularization": {
            "lambda_body_prior": float(cfg["lambda_body_prior"]),
            "lambda_velocity": float(cfg["lambda_velocity"]),
            "lambda_rotation_smoothness": float(cfg["lambda_rotation_smoothness"]),
            "lambda_scale_smoothness": float(cfg["lambda_scale_smoothness"]),
            "lambda_relative_pose_local": float(cfg["lambda_relative_pose_local"]),
            "lambda_relative_pose_multiscale": float(cfg["lambda_relative_pose_multiscale"]),
            "lambda_visual_rotation": float(cfg["lambda_visual_rotation"]),
            "lambda_visual_translation": float(
                cfg.get("lambda_visual_translation", 0.0)
            ),
            "visual_translation_updates_rotation": bool(
                cfg.get("visual_translation_updates_rotation", False)
            ),
            "lambda_pose_graph": float(cfg["lambda_pose_graph"]),
            "lambda_pose_graph_translation": float(
                cfg.get("lambda_pose_graph_translation", cfg["lambda_pose_graph"])
            ),
            "lambda_pose_graph_rotation": float(
                cfg.get("lambda_pose_graph_rotation", cfg["lambda_pose_graph"])
            ),
            "relative_pose_deltas": [int(v) for v in cfg["relative_pose_deltas"]],
            "pose_graph_deltas": [int(v) for v in cfg["pose_graph_deltas"]],
            "staged_optimization": bool(cfg["staged_optimization"]),
            "optimize_chunk_scale": bool(cfg["optimize_chunk_scale"]),
        },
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
