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


def _initialize_overlap_window(model, chunk_a, chunk_b):
    """Propagate the separator state without estimating pairwise Sim(3).

    The new chunk already observes timestamps whose body poses were estimated
    in the preceding window.  Those shared poses plus the persistent rig give
    a direct Sim(3) initial value.  This is state propagation inside the
    sliding-window solver, not a separate point-cloud alignment stage.
    """
    with torch.no_grad():
        log_scale, chunk_rotation, chunk_translation = model.sim3()
        body_rotation, body_center, extrinsic_rotation, extrinsic_translation = model.rig()
        seen_mask = model.obs_chunk <= int(chunk_a)
        seen_time = set(model.obs_time[seen_mask].detach().cpu().tolist())
        shared_ref = torch.nonzero(
            (model.obs_chunk == int(chunk_b))
            & (model.obs_camera == int(model.ref_camera_idx))
            & torch.as_tensor(
                [int(value) in seen_time for value in model.obs_time.detach().cpu()],
                dtype=torch.bool,
                device=model.device,
            ),
            as_tuple=False,
        ).flatten()

        fixed_metric_scale = not model.cfg.get("optimize_chunk_scale", True)
        ref_a_by_time = {
            int(model.obs_time[index]): int(index)
            for index in torch.nonzero(
                (model.obs_chunk == int(chunk_a))
                & (model.obs_camera == int(model.ref_camera_idx)),
                as_tuple=False,
            ).flatten().tolist()
        }
        rotation_candidates = []
        scale_candidates = []
        for obs_idx in shared_ref.tolist():
            time_idx = int(model.obs_time[obs_idx])
            camera_idx = int(model.obs_camera[obs_idx])
            # A fixed-metric model must not use the pre-alignment body pose as
            # its separator.  Before chunk B is placed, a shared timestamp's
            # body initializer is an average of two unrelated local frames
            # and can be tens of metres wrong.  Propagate the already placed
            # chunk-A reference observation directly instead.  This is a
            # closed-form state copy for x0, not a pairwise optimization stage.
            obs_a_idx = ref_a_by_time.get(time_idx) if fixed_metric_scale else None
            if obs_a_idx is not None:
                target_rotation = (
                    chunk_rotation[chunk_a] @ model.obs_rotation[obs_a_idx]
                )
            else:
                target_rotation = body_rotation[time_idx] @ extrinsic_rotation[camera_idx]
            candidate = target_rotation @ model.obs_rotation[obs_idx].transpose(-1, -2)
            rotation_candidates.append(candidate.detach().cpu().numpy())

            same_time = torch.nonzero(
                (model.obs_chunk == int(chunk_b))
                & (model.obs_time == time_idx)
                & (model.obs_camera != int(model.ref_camera_idx)),
                as_tuple=False,
            ).flatten()
            for cam_obs_idx in same_time.tolist():
                cam_idx = int(model.obs_camera[cam_obs_idx])
                local_delta = model.obs_center[cam_obs_idx] - model.obs_center[obs_idx]
                global_delta = (
                    body_rotation[time_idx]
                    @ (
                        extrinsic_translation[cam_idx]
                        - extrinsic_translation[model.ref_camera_idx]
                    )
                )
                rotated_delta = candidate @ local_delta
                denominator = torch.sum(rotated_delta ** 2)
                if float(denominator) > 1e-10:
                    scale = torch.sum(rotated_delta * global_delta) / denominator
                    if torch.isfinite(scale) and float(scale) > 1e-4:
                        scale_candidates.append(float(scale))

        if rotation_candidates:
            propagated_rotation = Rotation.from_matrix(
                np.stack(rotation_candidates, axis=0)
            ).mean().as_matrix()
            propagated_rotation = torch.as_tensor(
                propagated_rotation, dtype=model.dtype, device=model.device
            )
        else:
            propagated_rotation = chunk_rotation[chunk_a]
        if fixed_metric_scale:
            # A metric foundation model (for example MapAnything) requests a
            # fixed chunk scale.  State propagation must respect that choice;
            # estimating a new scale from the initially uncertain rig baseline
            # silently defeats optimize_chunk_scale=false before optimization
            # even starts.
            propagated_scale = float(torch.exp(log_scale[chunk_b]))
        elif scale_candidates:
            propagated_scale = float(np.median(scale_candidates))
        else:
            propagated_scale = float(torch.exp(log_scale[chunk_a]))
        propagated_scale = float(np.clip(propagated_scale, 0.2, 5.0))

        translation_candidates = []
        for obs_idx in shared_ref.tolist():
            time_idx = int(model.obs_time[obs_idx])
            camera_idx = int(model.obs_camera[obs_idx])
            obs_a_idx = ref_a_by_time.get(time_idx) if fixed_metric_scale else None
            if obs_a_idx is not None:
                target_center = (
                    torch.exp(log_scale[chunk_a])
                    * (chunk_rotation[chunk_a] @ model.obs_center[obs_a_idx])
                    + chunk_translation[chunk_a]
                )
            else:
                target_center = (
                    body_center[time_idx]
                    + body_rotation[time_idx] @ extrinsic_translation[camera_idx]
                )
            translation_candidates.append(
                target_center
                - propagated_scale * (propagated_rotation @ model.obs_center[obs_idx])
            )
        propagated_translation = (
            torch.stack(translation_candidates, dim=0).median(dim=0).values
            if translation_candidates
            else chunk_translation[chunk_a]
        )

        model.chunk_log_scale[chunk_b].copy_(
            torch.log(torch.as_tensor(propagated_scale, dtype=model.dtype, device=model.device))
        )
        model.chunk_rotvec[chunk_b].copy_(
            torch.as_tensor(
                Rotation.from_matrix(
                    propagated_rotation.detach().cpu().numpy()
                ).as_rotvec(),
                dtype=model.dtype,
                device=model.device,
            )
        )
        model.chunk_translation[chunk_b].copy_(propagated_translation)

        _, chunk_rotation, chunk_translation = model.sim3()
        ref_mask = (
            (model.obs_chunk == int(chunk_b))
            & (model.obs_camera == int(model.ref_camera_idx))
        )
        for obs_idx in torch.nonzero(ref_mask, as_tuple=False).flatten().tolist():
            time_idx = int(model.obs_time[obs_idx])
            if time_idx in seen_time and not fixed_metric_scale:
                continue
            rotation = chunk_rotation[chunk_b] @ model.obs_rotation[obs_idx]
            center = (
                torch.exp(model.chunk_log_scale[chunk_b])
                * (chunk_rotation[chunk_b] @ model.obs_center[obs_idx])
                + chunk_translation[chunk_b]
            )
            model.body_rotvec[time_idx].copy_(
                torch.as_tensor(
                    Rotation.from_matrix(rotation.detach().cpu().numpy()).as_rotvec(),
                    dtype=model.dtype,
                    device=model.device,
                )
            )
            model.body_center[time_idx].copy_(center)


def _separator_state(model, chunk_idx):
    """Detach the geometric hidden state passed to the next overlap."""
    with torch.no_grad():
        log_scale, chunk_rotation, chunk_translation = model.sim3()
        body_rotation, body_center, extrinsic_rotation, extrinsic_translation = model.rig()
        body_time = torch.unique(model.obs_time[model.obs_chunk == int(chunk_idx)])
        return {
            "chunk_log_scale": log_scale[chunk_idx].detach().clone(),
            "chunk_rotation": chunk_rotation[chunk_idx].detach().clone(),
            "chunk_translation": chunk_translation[chunk_idx].detach().clone(),
            "extrinsic_rotation": extrinsic_rotation.detach().clone(),
            "extrinsic_translation": extrinsic_translation.detach().clone(),
            "body_time": body_time.detach().clone(),
            "body_rotation": body_rotation[body_time].detach().clone(),
            "body_center": body_center[body_time].detach().clone(),
        }


def _serialize_separator(state, chunk_idx):
    return {
        "chunk": int(chunk_idx),
        "chunk_scale": float(torch.exp(state["chunk_log_scale"]).cpu()),
        "chunk_rotation": state["chunk_rotation"].cpu().numpy().tolist(),
        "chunk_translation": state["chunk_translation"].cpu().numpy().tolist(),
        "body_time": state["body_time"].cpu().numpy().tolist(),
        "body_rotation": state["body_rotation"].cpu().numpy().tolist(),
        "body_center": state["body_center"].cpu().numpy().tolist(),
        "extrinsic_rotation": state["extrinsic_rotation"].cpu().numpy().tolist(),
        "extrinsic_translation": state["extrinsic_translation"].cpu().numpy().tolist(),
    }


def _all_overlap_window_losses(model):
    """Evaluate the accumulated streaming factors as one batch objective."""
    chunk_count = int(model.chunk_log_scale.shape[0])
    if chunk_count <= 1:
        return model()
    window_losses = [
        model.overlap_window_loss(chunk_a, chunk_a + 1, carry=None)
        for chunk_a in range(chunk_count - 1)
    ]
    return {
        key: torch.stack([losses[key] for losses in window_losses]).mean()
        for key in window_losses[0]
    }


def _optimize_all_overlap_windows(model, cfg, history, global_iteration):
    """Jointly refine every chunk, body pose and shared-rig variable."""
    enabled = bool(cfg.get("overlap_full_optimize", True))
    iterations = int(cfg.get("overlap_full_iterations", 120)) if enabled else 0
    learning_rate = float(cfg.get("overlap_full_learning_rate", 0.0025))
    print_every = int(cfg.get("print_every", 25))
    early_stop_patience = int(cfg.get("overlap_full_early_stop_patience", 40))

    with torch.no_grad():
        initial_losses = _all_overlap_window_losses(model)
        initial_score = float(initial_losses["total"].detach().cpu())
    best_score = initial_score
    best_iteration = -1
    best_state = deepcopy(model.state_dict())
    last_best_iteration = -1

    if iterations <= 0:
        return {
            "enabled": enabled,
            "iterations_requested": iterations,
            "iterations_run": 0,
            "initial_objective": initial_score,
            "best_objective": best_score,
            "best_iteration": best_iteration,
        }, global_iteration

    trainable = [
        model.chunk_rotvec,
        model.chunk_translation,
        model.body_rotvec,
        model.body_center,
    ]
    if cfg.get("optimize_chunk_scale", True):
        trainable.append(model.chunk_log_scale)
    if cfg.get("optimize_extrinsic", True) and not cfg.get(
        "freeze_extrinsics_in_joint", False
    ):
        trainable.extend([model.extrinsic_rotvec, model.extrinsic_translation])
    if cfg.get("optimize_intrinsic", False):
        trainable.extend([model.log_fx, model.log_fy, model.cx, model.cy])
    _set_trainable_parameters(model, trainable)
    optimizer = _build_optimizer(trainable, learning_rate)

    print(
        "[RigAware one-stage] full-opt "
        f"windows={max(0, int(model.chunk_log_scale.shape[0]) - 1)} "
        f"iterations={iterations} lr={learning_rate:.4g}"
    )
    iterations_run = 0
    for full_iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        losses = _all_overlap_window_losses(model)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
        optimizer.step()
        if cfg.get("overlap_project_body_centers", False):
            model.project_body_centers_from_front()

        with torch.no_grad():
            evaluated = _all_overlap_window_losses(model)
        row = {
            key: float(value.detach().cpu()) for key, value in evaluated.items()
        }
        row.update(
            {
                "iteration": global_iteration,
                "full_iteration": full_iteration,
                "phase": "overlap_full_opt",
            }
        )
        history.append(row)
        score = row["total"]
        if score < best_score:
            best_score = score
            best_iteration = full_iteration
            last_best_iteration = full_iteration
            best_state = deepcopy(model.state_dict())

        if (
            full_iteration == 0
            or (full_iteration + 1) % print_every == 0
            or full_iteration == iterations - 1
        ):
            print(
                "[RigAware one-stage] full-opt "
                f"iter={full_iteration + 1}/{iterations} "
                f"total={row['total']:.6g} "
                f"rig_p={row['rig_position_rmse']:.6g} "
                f"rig_r={row['rig_rotation_rmse']:.6g} "
                f"point={row['point_rmse']:.6g} "
                f"pair_t={row.get('pairwise_translation_rmse', 0.0):.6g} "
                f"visual_r={row['visual_rotation_rmse']:.6g}"
            )
        iterations_run = full_iteration + 1
        global_iteration += 1
        if (
            early_stop_patience > 0
            and last_best_iteration >= 0
            and full_iteration - last_best_iteration >= early_stop_patience
        ):
            print(
                "[RigAware one-stage] full-opt early stop after "
                f"{early_stop_patience} iterations without improvement"
            )
            break

    model.load_state_dict(best_state)
    return {
        "enabled": enabled,
        "iterations_requested": iterations,
        "iterations_run": iterations_run,
        "initial_objective": initial_score,
        "best_objective": best_score,
        "best_iteration": best_iteration,
    }, global_iteration


def _optimize_overlap_one_stage(model, data, cfg, output_dir):
    """Sequential two-chunk windows with one coupled objective per overlap."""
    chunk_count = int(model.chunk_log_scale.shape[0])
    history = []
    hidden_states = []
    carry = None
    global_iteration = 0
    iterations = int(cfg.get("overlap_one_stage_iterations", 120))
    learning_rate = float(
        cfg.get("overlap_one_stage_learning_rate", cfg.get("learning_rate", 0.01))
    )
    print_every = int(cfg.get("print_every", 25))
    use_pairwise_init = bool(cfg.get("overlap_use_pairwise_sim3_init", False))

    if chunk_count == 1:
        hidden_states.append(_serialize_separator(_separator_state(model, 0), 0))

    for chunk_a in range(max(0, chunk_count - 1)):
        chunk_b = chunk_a + 1
        if not use_pairwise_init:
            _initialize_overlap_window(model, chunk_a, chunk_b)
        trainable = [
            model.chunk_rotvec,
            model.chunk_translation,
            model.body_rotvec,
            model.body_center,
        ]
        if cfg.get("optimize_chunk_scale", True):
            trainable.append(model.chunk_log_scale)
        if cfg.get("optimize_extrinsic", True):
            trainable.extend([model.extrinsic_rotvec, model.extrinsic_translation])
        _set_trainable_parameters(model, trainable)
        optimizer = _build_optimizer(trainable, learning_rate)

        best_score = float("inf")
        best_state = deepcopy(model.state_dict())
        print(
            f"[RigAware one-stage] window={chunk_a}-{chunk_b} "
            f"iterations={iterations} lr={learning_rate:.4g}"
        )
        for window_iteration in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            losses = model.overlap_window_loss(chunk_a, chunk_b, carry=carry)
            objective = losses["total"]
            replay_weight = float(cfg.get("lambda_overlap_replay", 1.0))
            if replay_weight > 0.0 and chunk_a > 0:
                previous = [
                    model.overlap_window_loss(previous_a, previous_a + 1, carry=None)["total"]
                    for previous_a in range(chunk_a)
                ]
                objective = objective + replay_weight * torch.stack(previous).mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
            optimizer.step()
            if cfg.get("overlap_project_body_centers", False):
                model.project_body_centers_from_front(chunk_a, chunk_b)

            row = {
                key: float(value.detach().cpu())
                for key, value in model.overlap_window_loss(
                    chunk_a, chunk_b, carry=carry
                ).items()
            }
            row.update(
                {
                    "iteration": global_iteration,
                    "window_iteration": window_iteration,
                    "phase": "overlap_one_stage",
                    "chunk_a": chunk_a,
                    "chunk_b": chunk_b,
                    "incremental_objective": float(objective.detach().cpu()),
                }
            )
            history.append(row)
            if row["total"] < best_score:
                best_score = row["total"]
                best_state = deepcopy(model.state_dict())
            if (
                window_iteration == 0
                or (window_iteration + 1) % print_every == 0
                or window_iteration == iterations - 1
            ):
                print(
                    f"[RigAware one-stage] window={chunk_a}-{chunk_b} "
                    f"iter={window_iteration + 1}/{iterations} "
                    f"total={row['total']:.6g} "
                    f"rig_p={row['rig_position_rmse']:.6g} "
                    f"rig_r={row['rig_rotation_rmse']:.6g} "
                    f"point={row['point_rmse']:.6g} "
                    f"pair_t={row.get('pairwise_translation_rmse', 0.0):.6g} "
                    f"visual_r={row['visual_rotation_rmse']:.6g}"
                )
            global_iteration += 1

        model.load_state_dict(best_state)
        carry = _separator_state(model, chunk_b)
        hidden_states.append(_serialize_separator(carry, chunk_b))

    chunk_wise_export = model.export_numpy()
    chunk_wise_metrics = _evaluate_metrics(model)
    with torch.no_grad():
        chunk_wise_objective = float(
            _all_overlap_window_losses(model)["total"].detach().cpu()
        )
    full_opt_diagnostics, global_iteration = _optimize_all_overlap_windows(
        model, cfg, history, global_iteration
    )
    export = model.export_numpy()
    final_metrics = _evaluate_metrics(model)
    with torch.no_grad():
        full_opt_objective = float(
            _all_overlap_window_losses(model)["total"].detach().cpu()
        )
    diagnostics = {
        "policy": "overlap_one_stage",
        "initialization": (
            "robust_pairwise_sim3_x0"
            if use_pairwise_init
            else "identity_with_previous_chunk_state_propagation"
        ),
        "pairwise_sim3_initialization": use_pairwise_init,
        "window_count": max(0, chunk_count - 1),
        "iterations_per_window": iterations,
        "chunk_wise": {
            "global_metrics": chunk_wise_metrics,
            "overlap_objective": chunk_wise_objective,
        },
        "full_opt": {
            **full_opt_diagnostics,
            "global_metrics": final_metrics,
            "overlap_objective": full_opt_objective,
        },
        "final": final_metrics,
        "transform_delta": _transform_diagnostics(export, data),
        "hidden_states": hidden_states,
        "num_camera_pose_observations": int(len(data.obs_chunk)),
        "num_pairwise_point_edges": int(len(data.point_chunk_a)),
        "num_pairwise_sim3_factors": int(len(data.pairwise_chunk_a)),
        "num_overlap_pose_ties": int(model.overlap_tie_obs_a.numel()),
        "num_overlap_scale_anchors": int(model.scale_anchor_chunk_a.numel()),
        "num_visual_rotation_constraints": int(len(data.visual_rotation_time_a)),
        "camera_order": data.camera_order,
        "reference_camera": data.reference_camera,
        "state_definition": [
            "boundary_chunk_sim3",
            "shared_rig_extrinsics",
            "boundary_body_poses",
        ],
    }
    _write_outputs(output_dir, data, export, history, diagnostics)
    absolute_sim3 = [
        (float(s), r.astype(np.float64), t.astype(np.float64))
        for s, r, t in zip(
            export["chunk_scale"],
            export["chunk_rotation"],
            export["chunk_translation"],
        )
    ]
    return {
        "absolute_sim3": absolute_sim3,
        "data": data,
        "export": export,
        "checkpoint_exports": {
            "chunk_wise": chunk_wise_export,
            "full_opt": export,
        },
        "history": history,
    }


def _post_rotation_refinement(model, cfg, history, global_iteration):
    """Improve the rotation objective without moving centers, scale or rig."""
    enabled = bool(cfg.get("post_rotation_refine", False))
    iterations = int(cfg.get("post_rotation_iterations", 120)) if enabled else 0
    learning_rate = float(cfg.get("post_rotation_learning_rate", 0.002))
    patience = int(cfg.get("post_rotation_early_stop_patience", 40))
    print_every = int(cfg.get("print_every", 25))

    with torch.no_grad():
        initial_losses = model()
        initial_score = float(
            model.rotation_objective(initial_losses).detach().cpu()
        )
    best_score = initial_score
    best_iteration = -1
    best_state = deepcopy(model.state_dict())
    last_best_iteration = -1
    if iterations <= 0:
        return {
            "enabled": enabled,
            "iterations_requested": iterations,
            "iterations_run": 0,
            "initial_objective": initial_score,
            "best_objective": best_score,
            "best_iteration": best_iteration,
        }, global_iteration

    trainable = [model.chunk_rotvec, model.body_rotvec]
    _set_trainable_parameters(model, trainable)
    optimizer = _build_optimizer(trainable, learning_rate)
    print(
        "[RigAware] post-rotation "
        f"iterations={iterations} lr={learning_rate:.4g}"
    )
    iterations_run = 0
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        losses = model()
        objective = model.rotation_objective(losses)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
        optimizer.step()

        with torch.no_grad():
            evaluated = model()
            score = float(model.rotation_objective(evaluated).detach().cpu())
        row = {
            key: float(value.detach().cpu()) for key, value in evaluated.items()
        }
        row.update(
            {
                "iteration": global_iteration,
                "post_rotation_iteration": iteration,
                "phase": "post_rotation",
                "rotation_objective": score,
            }
        )
        history.append(row)
        if score < best_score:
            best_score = score
            best_iteration = iteration
            last_best_iteration = iteration
            best_state = deepcopy(model.state_dict())

        if (
            iteration == 0
            or (iteration + 1) % print_every == 0
            or iteration == iterations - 1
        ):
            print(
                "[RigAware] post-rotation "
                f"iter={iteration + 1}/{iterations} "
                f"objective={score:.6g} "
                f"rig_r={row['rig_rotation_rmse']:.6g} "
                f"visual_r={row.get('visual_rotation_rmse', 0.0):.6g}"
            )
        iterations_run = iteration + 1
        global_iteration += 1
        if (
            patience > 0
            and last_best_iteration >= 0
            and iteration - last_best_iteration >= patience
        ):
            print(
                "[RigAware] post-rotation early stop after "
                f"{patience} iterations without improvement"
            )
            break

    model.load_state_dict(best_state)
    return {
        "enabled": enabled,
        "iterations_requested": iterations,
        "iterations_run": iterations_run,
        "initial_objective": initial_score,
        "best_objective": best_score,
        "best_iteration": best_iteration,
    }, global_iteration


def optimize_rig_aware_from_runner(runner, sequential_sim3):
    cfg = get_rig_aware_config(runner.config)
    if not cfg.get("enable", False):
        return None

    data = build_rig_aware_data(runner, sequential_sim3, cfg)
    device = _select_device(cfg)
    model = RigAwareJointModel(data, cfg, device=device).to(device)
    if cfg.get("optimization_policy") == "overlap_one_stage":
        return _optimize_overlap_one_stage(model, data, cfg, runner.output_dir)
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
    joint_export = model.export_numpy()
    post_rotation_diagnostics, global_iteration = _post_rotation_refinement(
        model, cfg, history, global_iteration
    )
    export = model.export_numpy()
    final_metrics = _evaluate_metrics(model)
    diagnostics = {
        "init": init_metrics,
        "best": best_metrics,
        "final": final_metrics,
        "post_rotation": post_rotation_diagnostics,
        "best_iteration": int(best_iteration),
        "transform_delta": _transform_diagnostics(export, data),
        "num_camera_pose_observations": int(len(data.obs_chunk)),
        "num_relative_rig_constraints": int(len(data.rig_rel_chunk)),
        "num_pairwise_point_edges": int(len(data.point_chunk_a)),
        "num_pairwise_sim3_factors": int(len(data.pairwise_chunk_a)),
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
        "checkpoint_exports": {
            "chunk_wise": joint_export,
            "full_opt": export,
        },
        "history": history,
    }
