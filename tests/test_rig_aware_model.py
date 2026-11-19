import math
import json
import tempfile
import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from rig_aware.config import DEFAULT_RIG_AWARE_CONFIG
from rig_aware.data import _gate_visual_translation_edges
from rig_aware.model import RigAwareJointModel
from rig_aware.optimizer import (
    _initialize_overlap_window,
    _optimize_overlap_one_stage,
    _post_rotation_refinement,
)


def _empty(shape, dtype=np.float64):
    return np.empty(shape, dtype=dtype)


def _make_data(chunk_count=1, time_count=1):
    identity = np.eye(3, dtype=np.float64)
    return SimpleNamespace(
        camera_order=["FRONT", "SIDE"],
        reference_camera="FRONT",
        chunk_ranges=[(idx, idx + 1) for idx in range(chunk_count)],
        time_values=np.arange(time_count, dtype=np.int64),
        obs_chunk=np.array([0, 0], dtype=np.int64),
        obs_time=np.array([0, 0], dtype=np.int64),
        obs_camera=np.array([0, 1], dtype=np.int64),
        obs_rotation=np.stack([identity, identity]),
        obs_center=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        rig_rel_chunk=np.array([0], dtype=np.int64),
        rig_rel_camera=np.array([1], dtype=np.int64),
        rig_rel_ref_rotation=identity[None],
        rig_rel_ref_center=np.array([[0.0, 0.0, 0.0]]),
        rig_rel_cam_rotation=identity[None],
        rig_rel_cam_center=np.array([[1.0, 0.0, 0.0]]),
        point_chunk_a=_empty(0, np.int64),
        point_chunk_b=_empty(0, np.int64),
        point_a=_empty((0, 3)),
        point_b=_empty((0, 3)),
        point_weight=_empty(0),
        scale_anchor_chunk_a=_empty(0, np.int64),
        scale_anchor_chunk_b=_empty(0, np.int64),
        scale_anchor_log_ratio=_empty(0),
        scale_anchor_weight=_empty(0),
        pairwise_chunk_a=_empty(0, np.int64),
        pairwise_chunk_b=_empty(0, np.int64),
        pairwise_log_scale=_empty(0),
        pairwise_rotation=_empty((0, 3, 3)),
        pairwise_translation=_empty((0, 3)),
        reproj_chunk=_empty(0, np.int64),
        reproj_time=_empty(0, np.int64),
        reproj_camera=_empty(0, np.int64),
        reproj_point=_empty((0, 3)),
        reproj_pixel=_empty((0, 2)),
        loop_chunk_a=_empty(0, np.int64),
        loop_chunk_b=_empty(0, np.int64),
        loop_log_scale=_empty(0),
        loop_rotvec=_empty((0, 3)),
        loop_translation=_empty((0, 3)),
        intrinsic_init=np.stack([identity, identity]),
        log_scale_init=np.zeros(chunk_count, dtype=np.float64),
        chunk_rotvec_init=np.zeros((chunk_count, 3), dtype=np.float64),
        chunk_translation_init=np.zeros((chunk_count, 3), dtype=np.float64),
        body_rotvec_init=np.zeros((time_count, 3), dtype=np.float64),
        body_center_init=np.zeros((time_count, 3), dtype=np.float64),
        extrinsic_rotvec_init=np.zeros((2, 3), dtype=np.float64),
        extrinsic_translation_init=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        pose_graph_time_a=_empty(0, np.int64),
        pose_graph_time_b=_empty(0, np.int64),
        pose_graph_rotation=_empty((0, 3, 3)),
        pose_graph_translation=_empty((0, 3)),
        pose_graph_weight=_empty(0),
        visual_rotation_time_a=_empty(0, np.int64),
        visual_rotation_time_b=_empty(0, np.int64),
        visual_rotation=_empty((0, 3, 3)),
        visual_rotation_weight=_empty(0),
        visual_rotation_diagnostics={},
        visual_translation_time_a=_empty(0, np.int64),
        visual_translation_time_b=_empty(0, np.int64),
        visual_translation_direction=_empty((0, 3)),
        visual_translation_weight=_empty(0),
        visual_translation_reliability=1.0,
        visual_translation_diagnostics={},
    )


def _make_model(data):
    cfg = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
    cfg["dtype"] = "float64"
    return RigAwareJointModel(data, cfg, device=torch.device("cpu"))


class RigAwareModelTest(unittest.TestCase):
    def test_overlap_state_propagation_preserves_fixed_metric_scale(self):
        data = _make_data(chunk_count=2, time_count=1)
        identity = np.eye(3, dtype=np.float64)
        data.obs_chunk = np.array([0, 0, 1, 1], dtype=np.int64)
        data.obs_time = np.zeros(4, dtype=np.int64)
        data.obs_camera = np.array([0, 1, 0, 1], dtype=np.int64)
        data.obs_rotation = np.stack([identity] * 4)
        # The second chunk has a deliberately inconsistent apparent rig
        # baseline.  A fixed-scale model must not infer scale from it.
        data.obs_center = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
             [100.0, 0.0, 0.0], [102.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        model = _make_model(data)
        model.cfg["optimize_chunk_scale"] = False
        with torch.no_grad():
            model.chunk_log_scale[1] = math.log(1.25)

        _initialize_overlap_window(model, 0, 1)

        self.assertAlmostEqual(
            torch.exp(model.chunk_log_scale[1]).item(), 1.25, places=10
        )
        self.assertAlmostEqual(model.chunk_translation[1, 0].item(), -125.0, places=8)
        self.assertAlmostEqual(model.body_center[0, 0].item(), 0.0, places=8)

    def test_unisim_overlap_tie_and_scale_anchor_are_joint_factors(self):
        data = _make_data(chunk_count=2, time_count=1)
        identity = np.eye(3, dtype=np.float64)
        data.obs_chunk = np.array([0, 0, 1, 1], dtype=np.int64)
        data.obs_time = np.zeros(4, dtype=np.int64)
        data.obs_camera = np.array([0, 1, 0, 1], dtype=np.int64)
        data.obs_rotation = np.stack([identity] * 4)
        data.obs_center = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
             [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            dtype=np.float64,
        )
        data.scale_anchor_chunk_a = np.array([0], dtype=np.int64)
        data.scale_anchor_chunk_b = np.array([1], dtype=np.int64)
        data.scale_anchor_log_ratio = np.array([math.log(2.0)], dtype=np.float64)
        data.scale_anchor_weight = np.ones(1, dtype=np.float64)
        cfg = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
        cfg.update(
            {
                "dtype": "float64",
                "lambda_overlap_pose_tie": 1.0,
                "lambda_overlap_scale_anchor": 1.0,
            }
        )
        model = RigAwareJointModel(data, cfg, device=torch.device("cpu"))

        before = model.overlap_window_loss(0, 1)
        with torch.no_grad():
            model.chunk_log_scale[1] = math.log(2.0)
        after = model.overlap_window_loss(0, 1)

        self.assertEqual(model.overlap_tie_obs_a.numel(), 2)
        self.assertGreater(float(before["overlap_scale_anchor"]), 0.0)
        self.assertAlmostEqual(float(after["overlap_scale_anchor"]), 0.0, places=10)
        self.assertLess(float(after["overlap_tie_translation"]), float(before["overlap_tie_translation"]))

    def test_post_rotation_refinement_does_not_move_translation_scale_or_rig(self):
        model = _make_model(_make_data())
        with torch.no_grad():
            model.body_rotvec[0, 2] = 0.1
        cfg = deepcopy(model.cfg)
        cfg.update(
            {
                "post_rotation_refine": True,
                "post_rotation_iterations": 40,
                "post_rotation_learning_rate": 0.01,
                "post_rotation_early_stop_patience": 20,
                "print_every": 100,
            }
        )
        unchanged = {
            "chunk_log_scale": model.chunk_log_scale.detach().clone(),
            "chunk_translation": model.chunk_translation.detach().clone(),
            "body_center": model.body_center.detach().clone(),
            "extrinsic_rotvec": model.extrinsic_rotvec.detach().clone(),
            "extrinsic_translation": model.extrinsic_translation.detach().clone(),
        }

        diagnostics, _ = _post_rotation_refinement(model, cfg, [], 0)

        self.assertLess(
            diagnostics["best_objective"], diagnostics["initial_objective"]
        )
        for name, expected in unchanged.items():
            self.assertTrue(torch.equal(getattr(model, name), expected), name)

    def test_overlap_optimizer_preserves_pairwise_sim3_initialization(self):
        data = _make_data(chunk_count=2, time_count=1)
        data.chunk_translation_init[1, 0] = 2.0
        cfg = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
        cfg.update(
            {
                "dtype": "float64",
                "overlap_use_pairwise_sim3_init": True,
                "overlap_one_stage_iterations": 0,
                "overlap_full_optimize": False,
            }
        )
        model = RigAwareJointModel(data, cfg, device=torch.device("cpu"))
        with tempfile.TemporaryDirectory() as output_dir:
            result = _optimize_overlap_one_stage(model, data, cfg, output_dir)
            with open(f"{output_dir}/rig_aware/diagnostics.json") as f:
                diagnostics = json.load(f)

        self.assertTrue(diagnostics["pairwise_sim3_initialization"])
        self.assertEqual(diagnostics["initialization"], "robust_pairwise_sim3_x0")
        self.assertAlmostEqual(
            result["checkpoint_exports"]["chunk_wise"]["chunk_translation"][1, 0],
            2.0,
            places=8,
        )

    def test_overlap_optimizer_passes_hidden_state_across_three_chunks(self):
        data = _make_data(chunk_count=3, time_count=4)
        identity = np.eye(3, dtype=np.float64)
        observations = []
        # Chunk-local origins advance by one metre.  Consecutive chunks share
        # one timestamp, so the expected global translations are 0, 1, 2.
        for chunk_idx, times in enumerate(((0, 1), (1, 2), (2, 3))):
            for time_idx in times:
                local_front = float(time_idx - chunk_idx)
                observations.extend(
                    [
                        (chunk_idx, time_idx, 0, local_front),
                        (chunk_idx, time_idx, 1, local_front + 1.0),
                    ]
                )
        data.obs_chunk = np.array([v[0] for v in observations], dtype=np.int64)
        data.obs_time = np.array([v[1] for v in observations], dtype=np.int64)
        data.obs_camera = np.array([v[2] for v in observations], dtype=np.int64)
        data.obs_rotation = np.stack([identity] * len(observations))
        data.obs_center = np.array([[v[3], 0.0, 0.0] for v in observations])
        data.point_chunk_a = np.array([0, 1], dtype=np.int64)
        data.point_chunk_b = np.array([1, 2], dtype=np.int64)
        data.point_a = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        data.point_b = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        data.point_weight = np.ones(2, dtype=np.float64)
        data.rig_rel_chunk = _empty(0, np.int64)
        data.rig_rel_camera = _empty(0, np.int64)
        data.rig_rel_ref_rotation = _empty((0, 3, 3))
        data.rig_rel_ref_center = _empty((0, 3))
        data.rig_rel_cam_rotation = _empty((0, 3, 3))
        data.rig_rel_cam_center = _empty((0, 3))

        cfg = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
        cfg.update(
            {
                "dtype": "float64",
                "robust_loss": "huber",
                "overlap_one_stage_iterations": 100,
                "overlap_one_stage_learning_rate": 0.03,
                "overlap_full_iterations": 60,
                "overlap_full_learning_rate": 0.01,
                "optimize_chunk_scale": False,
                "optimize_extrinsic": False,
                "lambda_point": 2.0,
                "lambda_overlap_chunk_state": 20.0,
                "print_every": 200,
            }
        )
        model = RigAwareJointModel(data, cfg, device=torch.device("cpu"))
        with tempfile.TemporaryDirectory() as output_dir:
            result = _optimize_overlap_one_stage(model, data, cfg, output_dir)
            with open(f"{output_dir}/rig_aware/diagnostics.json") as f:
                diagnostics = json.load(f)

        translations = result["export"]["chunk_translation"][:, 0]
        self.assertEqual(diagnostics["window_count"], 2)
        self.assertEqual(len(diagnostics["hidden_states"]), 2)
        self.assertFalse(diagnostics["pairwise_sim3_initialization"])
        self.assertEqual(
            set(result["checkpoint_exports"]), {"chunk_wise", "full_opt"}
        )
        self.assertLessEqual(
            diagnostics["full_opt"]["overlap_objective"],
            diagnostics["chunk_wise"]["overlap_objective"] + 1e-10,
        )
        self.assertAlmostEqual(translations[0], 0.0, places=8)
        self.assertGreater(translations[1], 0.5)
        self.assertGreater(translations[2], translations[1] + 0.5)

    def test_overlap_window_jointly_couples_chunk_body_and_rig(self):
        data = _make_data(chunk_count=2, time_count=1)
        identity = np.eye(3, dtype=np.float64)
        data.obs_chunk = np.array([0, 0, 1, 1], dtype=np.int64)
        data.obs_time = np.array([0, 0, 0, 0], dtype=np.int64)
        data.obs_camera = np.array([0, 1, 0, 1], dtype=np.int64)
        data.obs_rotation = np.stack([identity] * 4)
        # Chunk 1 uses a local origin shifted by -2 m.  Its correct global
        # Sim(3) translation is therefore +2 m.
        data.obs_center = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        data.point_chunk_a = np.array([0], dtype=np.int64)
        data.point_chunk_b = np.array([1], dtype=np.int64)
        data.point_a = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        data.point_b = np.array([[-2.0, 0.0, 0.0]], dtype=np.float64)
        data.point_weight = np.array([1.0], dtype=np.float64)
        model = _make_model(data)
        model.cfg["robust_loss"] = "huber"
        model.cfg["lambda_point"] = 1.0

        initial = model.overlap_window_loss(0, 1)
        initial["total"].backward()

        self.assertGreater(initial["point_rmse"].item(), 1.0)
        self.assertGreater(
            torch.linalg.norm(model.chunk_translation.grad[1]).item(), 0.0
        )
        self.assertGreater(torch.linalg.norm(model.body_center.grad).item(), 0.0)
        self.assertGreater(
            torch.linalg.norm(model.extrinsic_translation.grad).item(), 0.0
        )

        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.chunk_translation[1, 0] = 2.0
        aligned = model.overlap_window_loss(0, 1)
        self.assertLess(aligned["total"].item(), initial["total"].item())
        self.assertLess(aligned["point_rmse"].item(), 1e-10)

    def test_pairwise_sim3_is_a_factor_not_an_initialization(self):
        data = _make_data(chunk_count=2, time_count=1)
        data.pairwise_chunk_a = np.array([0], dtype=np.int64)
        data.pairwise_chunk_b = np.array([1], dtype=np.int64)
        data.pairwise_log_scale = np.array([math.log(2.0)], dtype=np.float64)
        data.pairwise_rotation = np.eye(3, dtype=np.float64)[None]
        data.pairwise_translation = np.array([[3.0, 0.0, 0.0]], dtype=np.float64)
        model = _make_model(data)
        model.cfg["lambda_pairwise_sim3"] = 1.0

        # Parameters still start at identity; the measurement supplies a
        # gradient inside the joint window objective rather than x0.
        self.assertAlmostEqual(model.chunk_log_scale[1].item(), 0.0)
        self.assertAlmostEqual(model.chunk_translation[1, 0].item(), 0.0)
        loss = model.overlap_window_loss(0, 1)
        loss["total"].backward()
        self.assertGreater(abs(model.chunk_log_scale.grad[1].item()), 0.0)
        self.assertGreater(abs(model.chunk_translation.grad[1, 0].item()), 0.0)

        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            model.chunk_log_scale[1] = math.log(2.0)
            model.chunk_translation[1, 0] = 3.0
        aligned = model.overlap_window_loss(0, 1)
        self.assertLess(aligned["pairwise_scale_rmse"].item(), 1e-10)
        self.assertLess(aligned["pairwise_translation_rmse"].item(), 1e-10)

    def test_body_center_projection_matches_transformed_front_consensus(self):
        data = _make_data(chunk_count=2, time_count=1)
        identity = np.eye(3, dtype=np.float64)
        data.obs_chunk = np.array([0, 1], dtype=np.int64)
        data.obs_time = np.array([0, 0], dtype=np.int64)
        data.obs_camera = np.array([0, 0], dtype=np.int64)
        data.obs_rotation = np.stack([identity, identity])
        data.obs_center = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        model = _make_model(data)
        with torch.no_grad():
            model.chunk_translation[1, 0] = 1.0
            model.body_center[0, 0] = 99.0

        model.project_body_centers_from_front()

        # Both transformed observations equal [2, 0, 0].
        self.assertAlmostEqual(model.body_center[0, 0].item(), 2.0, places=8)

    def test_visual_translation_gate_suppresses_high_support_outlier(self):
        translation = (
            np.array([0, 1, 2, 3], dtype=np.int64),
            np.array([1, 2, 3, 4], dtype=np.int64),
            np.array(
                [[1.0, 0.0, 0.0], [1.0, 0.02, 0.0], [1.0, -0.01, 0.0], [0.0, 1.0, 0.0]],
                dtype=np.float64,
            ),
            np.array([20.0, 20.0, 20.0, 1000.0], dtype=np.float64),
        )
        rotations = np.repeat(np.eye(3, dtype=np.float64)[None], 5, axis=0)
        centers = np.zeros((5, 3), dtype=np.float64)
        centers[:, 0] = np.arange(5, dtype=np.float64)

        gated = _gate_visual_translation_edges(
            translation,
            rotations,
            centers,
            {"prior_consistency_gate": True, "support_clip": [0.25, 2.0]},
        )

        self.assertLess(gated[3][-1], 0.1 * np.median(gated[3][:-1]))
        self.assertEqual(gated[4]["by_delta"]["1"]["gate_below_0p1"], 1)
        self.assertLess(gated[4]["reliability"], 1.0)

    def test_front_anchor_and_relative_rig_are_zero_for_consistent_rig(self):
        model = _make_model(_make_data())

        front = model.front_anchor_loss()
        relative = model.relative_rig_loss()

        self.assertLess(front["front_position_rmse"].item(), 1e-10)
        self.assertLess(front["front_rotation_rmse"].item(), 1e-10)
        self.assertLess(relative["rig_relative_position_rmse"].item(), 1e-10)
        self.assertLess(relative["rig_relative_rotation_rmse"].item(), 1e-10)

    def test_extrinsic_prior_is_around_initial_calibration(self):
        model = _make_model(_make_data())
        initial = model.prior_loss()
        self.assertLess(initial["extrinsic_prior"].item(), 1e-10)
        self.assertLess(initial["extrinsic_rotation_prior"].item(), 1e-10)

        with torch.no_grad():
            model.extrinsic_translation[1, 1] += 0.1
            model.extrinsic_rotvec[1, 2] += 0.05
        perturbed = model.prior_loss()
        self.assertGreater(perturbed["extrinsic_prior"].item(), 0.0)
        self.assertGreater(perturbed["extrinsic_rotation_prior"].item(), 0.0)

    def test_loop_loss_uses_chunk_a_to_chunk_b_measurement(self):
        data = _make_data(chunk_count=2)
        angle = math.pi / 2.0
        rotation_b = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        translation_b = np.array([3.0, 4.0, 5.0], dtype=np.float64)
        data.log_scale_init[1] = math.log(2.0)
        data.chunk_rotvec_init[1] = np.array([0.0, 0.0, angle])
        data.chunk_translation_init[1] = translation_b
        data.loop_chunk_a = np.array([0], dtype=np.int64)
        data.loop_chunk_b = np.array([1], dtype=np.int64)
        data.loop_log_scale = np.array([math.log(0.5)], dtype=np.float64)
        data.loop_rotvec = np.array([[0.0, 0.0, -angle]], dtype=np.float64)
        data.loop_translation = (0.5 * rotation_b.T @ (-translation_b))[None]

        loop = _make_model(data).loop_loss()

        self.assertLess(loop["loop_scale_rmse"].item(), 1e-10)
        self.assertLess(loop["loop_rotation_rmse"].item(), 1e-10)
        self.assertLess(loop["loop_translation_rmse"].item(), 1e-10)

    def test_constant_body_motion_has_zero_smoothness(self):
        data = _make_data(time_count=5)
        data.body_center_init[:, 0] = np.arange(5, dtype=np.float64)
        data.body_rotvec_init[:, 2] = 0.05 * np.arange(5, dtype=np.float64)

        smooth = _make_model(data).trajectory_smoothness_loss()

        self.assertLess(smooth["velocity_rmse"].item(), 1e-10)
        self.assertLess(smooth["rotation_smoothness_rmse"].item(), 1e-8)

    def test_body_motion_jump_is_penalized(self):
        data = _make_data(time_count=5)
        data.body_center_init[:, 0] = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
        data.body_rotvec_init[:, 2] = np.array([0.0, 0.05, 0.10, 0.35, 0.40])

        smooth = _make_model(data).trajectory_smoothness_loss()

        self.assertGreater(smooth["velocity"].item(), 0.0)
        self.assertGreater(smooth["rotation_smoothness"].item(), 0.0)

    def test_scale_jump_is_penalized(self):
        data = _make_data(chunk_count=3)
        model = _make_model(data)
        self.assertLess(model.scale_smoothness_loss()["scale_smoothness_rmse"].item(), 1e-10)

        with torch.no_grad():
            model.chunk_log_scale[1] = math.log(1.2)
            model.chunk_log_scale[2] = math.log(0.8)
        self.assertGreater(model.scale_smoothness_loss()["scale_smoothness"].item(), 0.0)

    def test_body_prior_is_around_per_scene_initialization(self):
        model = _make_model(_make_data(time_count=3))
        self.assertLess(model.prior_loss()["body_prior"].item(), 1e-10)

        with torch.no_grad():
            model.body_center[1, 0] += 0.2
            model.body_rotvec[2, 1] += 0.05
        self.assertGreater(model.prior_loss()["body_prior"].item(), 0.0)

    def test_multiscale_relative_pose_prior_preserves_initial_shape(self):
        data = _make_data(time_count=25)
        data.body_center_init[:, 0] = np.arange(25, dtype=np.float64) * 0.2
        data.body_rotvec_init[:, 2] = np.arange(25, dtype=np.float64) * 0.01
        model = _make_model(data)

        initial = model.relative_pose_prior_loss()
        self.assertLess(initial["relative_pose_local_translation_rmse"].item(), 1e-10)
        self.assertLess(initial["relative_pose_local_rotation_rmse"].item(), 1e-8)
        self.assertLess(initial["relative_pose_multiscale_translation_rmse"].item(), 1e-10)
        self.assertLess(initial["relative_pose_multiscale_rotation_rmse"].item(), 1e-8)

        with torch.no_grad():
            model.body_center[12, 1] += 0.1
            model.body_rotvec[12, 0] += 0.03
        perturbed = model.relative_pose_prior_loss()
        self.assertGreater(perturbed["relative_pose_local_translation"].item(), 0.0)
        self.assertGreater(perturbed["relative_pose_local_rotation"].item(), 0.0)
        self.assertGreater(perturbed["relative_pose_multiscale_translation"].item(), 0.0)
        self.assertGreater(perturbed["relative_pose_multiscale_rotation"].item(), 0.0)

    def test_pose_graph_is_zero_for_matching_relative_se3(self):
        data = _make_data(time_count=2)
        data.body_center_init[1] = np.array([1.0, 0.0, 0.0])
        data.body_rotvec_init[1, 2] = math.pi / 4.0
        data.pose_graph_time_a = np.array([0], dtype=np.int64)
        data.pose_graph_time_b = np.array([1], dtype=np.int64)
        data.pose_graph_rotation = np.array(
            [
                [
                    [math.sqrt(0.5), -math.sqrt(0.5), 0.0],
                    [math.sqrt(0.5), math.sqrt(0.5), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ],
            dtype=np.float64,
        )
        data.pose_graph_translation = np.array([[1.0, 0.0, 0.0]])
        data.pose_graph_weight = np.array([1.0])

        graph = _make_model(data).pose_graph_loss()

        self.assertLess(graph["pose_graph_translation_rmse"].item(), 1e-10)
        self.assertLess(graph["pose_graph_rotation_rmse"].item(), 1e-8)

    def test_pose_graph_penalizes_trajectory_drift(self):
        data = _make_data(time_count=2)
        data.pose_graph_time_a = np.array([0], dtype=np.int64)
        data.pose_graph_time_b = np.array([1], dtype=np.int64)
        data.pose_graph_rotation = np.eye(3, dtype=np.float64)[None]
        data.pose_graph_translation = np.array([[1.0, 0.0, 0.0]])
        data.pose_graph_weight = np.array([1.0])
        model = _make_model(data)
        with torch.no_grad():
            model.body_center[1] = torch.tensor([1.0, 0.4, 0.0], dtype=torch.float64)

        graph = model.pose_graph_loss()

        self.assertGreater(graph["pose_graph_translation"].item(), 0.0)

    def test_rotation_objective_ignores_translation_only_error(self):
        data = _make_data(time_count=2)
        data.pose_graph_time_a = np.array([0], dtype=np.int64)
        data.pose_graph_time_b = np.array([1], dtype=np.int64)
        data.pose_graph_rotation = np.eye(3, dtype=np.float64)[None]
        data.pose_graph_translation = np.array([[1.0, 0.0, 0.0]])
        data.pose_graph_weight = np.array([1.0])
        model = _make_model(data)
        model.cfg["lambda_pose_graph_translation"] = 1.0
        model.cfg["lambda_pose_graph_rotation"] = 1.0
        losses = model()

        self.assertGreater(losses["total"].item(), 0.0)
        self.assertLess(model.rotation_objective(losses).item(), 1e-10)

    def test_visual_rotation_factor_matches_body_increment(self):
        data = _make_data(time_count=2)
        angle = math.pi / 12.0
        data.body_rotvec_init[1, 2] = angle
        data.visual_rotation_time_a = np.array([0], dtype=np.int64)
        data.visual_rotation_time_b = np.array([1], dtype=np.int64)
        data.visual_rotation = np.array(
            [
                [
                    [math.cos(angle), -math.sin(angle), 0.0],
                    [math.sin(angle), math.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ],
            dtype=np.float64,
        )
        data.visual_rotation_weight = np.array([1.0], dtype=np.float64)
        model = _make_model(data)
        visual = model.visual_rotation_loss()
        self.assertLess(visual["visual_rotation_rmse"].item(), 1e-8)

        with torch.no_grad():
            model.body_rotvec[1, 2] += 0.1
        visual = model.visual_rotation_loss()
        self.assertGreater(visual["visual_rotation"].item(), 0.0)

    def test_visual_rotation_weight_does_not_enable_translation_factor(self):
        data = _make_data(time_count=2)
        data.body_center_init[1] = np.array([1.0, 0.0, 0.0])
        data.visual_translation_time_a = np.array([0], dtype=np.int64)
        data.visual_translation_time_b = np.array([1], dtype=np.int64)
        data.visual_translation_direction = np.array([[0.0, 1.0, 0.0]])
        data.visual_translation_weight = np.array([1.0])
        model = _make_model(data)
        model.cfg["lambda_visual_rotation"] = 3.0
        model.cfg["lambda_visual_translation"] = 0.0

        rotation_only = model()
        self.assertGreater(rotation_only["visual_translation"].item(), 0.0)

        model.cfg["lambda_visual_translation"] = 2.0
        with_translation = model()
        expected_delta = 2.0 * rotation_only["visual_translation"]
        self.assertTrue(
            torch.allclose(
                with_translation["total"] - rotation_only["total"],
                expected_delta,
                atol=1e-12,
                rtol=1e-12,
            )
        )

    def test_visual_translation_does_not_update_rotation_by_default(self):
        data = _make_data(time_count=2)
        data.body_center_init[1] = np.array([1.0, 0.0, 0.0])
        data.body_rotvec_init[0, 2] = 0.2
        data.visual_translation_time_a = np.array([0], dtype=np.int64)
        data.visual_translation_time_b = np.array([1], dtype=np.int64)
        data.visual_translation_direction = np.array([[0.0, 1.0, 0.0]])
        data.visual_translation_weight = np.array([1.0])
        model = _make_model(data)

        loss = model.visual_translation_loss()["visual_translation"]
        loss.backward()

        self.assertIsNone(model.body_rotvec.grad)
        self.assertIsNotNone(model.body_center.grad)
        self.assertGreater(torch.linalg.norm(model.body_center.grad).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
