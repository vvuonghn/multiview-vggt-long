import math
import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from rig_aware.config import DEFAULT_RIG_AWARE_CONFIG
from rig_aware.data import _gate_visual_translation_edges
from rig_aware.model import RigAwareJointModel


def _empty(shape, dtype=np.float64):
    return np.empty(shape, dtype=dtype)


def _make_data(chunk_count=1, time_count=1):
    identity = np.eye(3, dtype=np.float64)
    return SimpleNamespace(
        camera_order=["FRONT", "SIDE"],
        reference_camera="FRONT",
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
    )


def _make_model(data):
    cfg = deepcopy(DEFAULT_RIG_AWARE_CONFIG)
    cfg["dtype"] = "float64"
    return RigAwareJointModel(data, cfg, device=torch.device("cpu"))


class RigAwareModelTest(unittest.TestCase):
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
