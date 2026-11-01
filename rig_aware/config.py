from copy import deepcopy


DEFAULT_RIG_AWARE_CONFIG = {
    "enable": False,
    "reference_camera": None,
    "max_iterations": 300,
    "learning_rate": 0.03,
    "optimize_extrinsic": True,
    "optimize_intrinsic": False,
    "optimize_chunk_scale": True,
    "staged_optimization": False,
    "rotation_iteration_ratio": 0.25,
    "translation_iteration_ratio": 0.35,
    "translation_learning_rate_scale": 0.7,
    "fine_learning_rate_scale": 0.35,
    "coarse_iteration_ratio": 0.6,
    "scheduler_patience": 30,
    "scheduler_factor": 0.5,
    "early_stop_patience": 80,
    "device": "cuda",
    "dtype": "float32",
    "print_every": 25,
    "point_edges_per_pair": 20000,
    "point_confidence_percentile": None,
    "reproj_points_per_frame": 256,
    "seed": 42,
    "robust_loss": "cauchy",
    "lambda_rig_position": 0.5,
    "lambda_rig_rotation": 0.5,
    "lambda_front_position": 2.0,
    "lambda_front_rotation": 2.0,
    "lambda_relative_position": 1.0,
    "lambda_relative_rotation": 1.0,
    "lambda_point": 1.0,
    # UniSim-style factors.  The pose tie keeps duplicate local camera poses
    # consistent across a chunk overlap, while the scale anchor uses the
    # median ratio of camera-frame depths at matching pixels.  Both remain in
    # the same objective as the body/rig bridge.
    "lambda_overlap_pose_tie": 0.0,
    "lambda_overlap_scale_anchor": 0.0,
    "lambda_pairwise_sim3": 0.0,
    "lambda_reproj": 0.0,
    "lambda_loop": 2.0,
    "lambda_chunk_prior": 0.1,
    "lambda_body_prior": 0.0,
    "lambda_velocity": 0.0,
    "lambda_rotation_smoothness": 0.0,
    "lambda_scale_smoothness": 0.0,
    "lambda_relative_pose_local": 0.0,
    "lambda_relative_pose_multiscale": 0.0,
    "relative_pose_deltas": [1, 5, 10, 20],
    "lambda_pose_graph": 0.0,
    "pose_graph_deltas": [1, 5, 10, 20],
    "pose_graph_full_support": 3,
    "robust_init_iterations": 5,
    "body_rotation_initialization": "robust_multicamera",
    "lambda_extrinsic_rotation_prior": 0.1,
    "lambda_intrinsic_prior": 1e-4,
    "lambda_extrinsic_prior": 0.1,
    "sigma_position": 1.0,
    "sigma_rotation": 0.05,
    "sigma_front_position": 1.0,
    "sigma_front_rotation": 0.05,
    "sigma_relative_position": 0.25,
    "sigma_relative_rotation": 0.05,
    "sigma_point": 1.0,
    "sigma_overlap_tie_translation": 0.25,
    "sigma_overlap_tie_rotation": 0.025,
    "sigma_overlap_scale_anchor": 0.05,
    "sigma_pairwise_translation": 0.25,
    "sigma_pairwise_rotation": 0.025,
    "sigma_pairwise_scale": 0.05,
    "sigma_pixel": 4.0,
    "sigma_loop_translation": 1.0,
    "sigma_loop_rotation": 0.05,
    "sigma_chunk_translation": 1.0,
    "sigma_chunk_rotation": 0.05,
    "sigma_chunk_scale": 0.1,
    "sigma_body_translation": 1.0,
    "sigma_body_rotation": 0.1,
    "sigma_velocity": 0.5,
    "sigma_rotation_velocity": 0.05,
    "sigma_scale_smoothness": 0.05,
    "sigma_relative_pose_translation": 0.10,
    "sigma_relative_pose_rotation": 0.03,
    "sigma_pose_graph_translation": 0.25,
    "sigma_pose_graph_rotation": 0.05,
    "pose_graph_consensus_translation_sigma": 0.25,
    "pose_graph_consensus_rotation_sigma": 0.05,
    "robust_init_translation_sigma": 0.50,
    "robust_init_rotation_sigma": 0.10,
    "sigma_extrinsic_translation": 0.25,
    "sigma_extrinsic_rotation": 0.035,
    "lambda_visual_rotation": 0.0,
    # Essential-matrix translation directions are substantially less reliable
    # than visual rotations. Keep them opt-in and tune them independently.
    "lambda_visual_translation": 0.0,
    # RRE is selected by the dedicated SO(3) factors. Translation directions
    # may move centers but must not pull body rotations during the joint phase.
    "visual_translation_updates_rotation": False,
    "sigma_visual_rotation": 0.02,
    "visual_rotation": {"enable": False, "deltas": [1], "min_inliers": 10},
    # Translation recovered from an essential matrix is fragile at long
    # baselines and during low-parallax turns. Keep its temporal support short
    # and calibrate match support against the frozen VGGT trajectory.
    "visual_translation": {
        "deltas": [1, 2],
        "prior_consistency_gate": True,
        "support_clip": [0.25, 2.0],
    },
    "optimization_policy": "default",
    # Streaming one-stage policy.  Each adjacent chunk pair is optimized with
    # one coupled Sim(3)-body-rig objective.  A robust pairwise Sim(3) may be
    # used only as x0; it remains fully trainable in the joint solve.
    "overlap_use_pairwise_sim3_init": False,
    "overlap_one_stage_iterations": 120,
    "overlap_one_stage_learning_rate": 0.01,
    # After the streaming windows have supplied a stable initialization, run
    # one sparse batch refinement over every accumulated overlap factor.  This
    # is the same Sim(3)-body-rig objective with all windows relinearized at
    # once, not a second pairwise alignment pipeline.
    "overlap_full_optimize": True,
    "overlap_full_iterations": 120,
    "overlap_full_learning_rate": 0.0025,
    "overlap_full_early_stop_patience": 40,
    # With an identity reference-camera extrinsic, body center and transformed
    # reference-camera center are the same physical variable. Optionally solve
    # that block exactly after each joint update instead of relying on a soft
    # penalty between two redundant parameterizations.
    "overlap_project_body_centers": False,
    # Optional RRE-first polish after the regular global joint solve.  Chunk
    # and body rotations remain coupled by the same rig/visual factors while
    # translation, scale and the shared rig are held at the selected joint
    # checkpoint, preventing a lower rotation loss from introducing ATE drift.
    "post_rotation_refine": False,
    "post_rotation_iterations": 120,
    "post_rotation_learning_rate": 0.002,
    "post_rotation_early_stop_patience": 40,
    "lambda_overlap_chunk_state": 10.0,
    "lambda_overlap_rig_state": 5.0,
    "lambda_overlap_body_state": 2.0,
    # Keep earlier overlap factors alive while a new window is added.  This is
    # incremental smoothing of one objective (not a second alignment stage),
    # and lets the single shared rig variable see every processed region.
    "lambda_overlap_replay": 1.0,
    "restore_phase_best": False,
    "freeze_extrinsics_in_joint": False,
    "min_depth": 1e-6,
}


def get_rig_aware_config(config):
    out = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
    out.update(config.get("Model", {}).get("rig_aware", {}))
    return out
