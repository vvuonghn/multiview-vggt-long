from copy import deepcopy


DEFAULT_RIG_AWARE_CONFIG = {
    "enable": False,
    "reference_camera": None,
    "max_iterations": 300,
    "learning_rate": 0.03,
    "device": "cuda",
    "dtype": "float32",
    "print_every": 25,
    "point_edges_per_pair": 20000,
    "reproj_points_per_frame": 256,
    "seed": 42,
    "robust_loss": "cauchy",
    "lambda_rig_position": 1.0,
    "lambda_rig_rotation": 1.0,
    "lambda_point": 1.0,
    "lambda_reproj": 0.0,
    "lambda_intrinsic_prior": 1e-4,
    "lambda_extrinsic_prior": 1e-4,
    "sigma_position": 1.0,
    "sigma_rotation": 0.05,
    "sigma_point": 1.0,
    "sigma_pixel": 4.0,
    "sigma_rig_size": 10.0,
    "min_depth": 1e-6,
}


def get_rig_aware_config(config):
    out = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
    out.update(config.get("Model", {}).get("rig_aware", {}))
    return out

