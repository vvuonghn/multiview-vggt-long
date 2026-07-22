from copy import deepcopy


DEFAULT_RIG_AWARE_CONFIG = {
    "enable": False,
    "reference_camera": None,
    "max_iterations": 300,
    "learning_rate": 0.03,
    "optimize_extrinsic": True,
    "optimize_intrinsic": False,
    "fine_learning_rate_scale": 0.35,
    "coarse_iteration_ratio": 0.6,
    "scheduler_patience": 30,
    "scheduler_factor": 0.5,
    "early_stop_patience": 80,
    "device": "cuda",
    "dtype": "float32",
    "print_every": 25,
    "point_edges_per_pair": 20000,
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
    "lambda_reproj": 0.0,
    "lambda_loop": 2.0,
    "lambda_chunk_prior": 0.1,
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
    "sigma_pixel": 4.0,
    "sigma_loop_translation": 1.0,
    "sigma_loop_rotation": 0.05,
    "sigma_chunk_translation": 1.0,
    "sigma_chunk_rotation": 0.05,
    "sigma_chunk_scale": 0.1,
    "sigma_extrinsic_translation": 0.25,
    "sigma_extrinsic_rotation": 0.035,
    "min_depth": 1e-6,
}


def get_rig_aware_config(config):
    out = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
    out.update(config.get("Model", {}).get("rig_aware", {}))
    return out
