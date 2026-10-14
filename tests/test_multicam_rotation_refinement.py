import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.refine_multicam_rotation import (
    consensus_deltas,
    infer_rig_rotations,
    integrate,
)
from rig_aware.visual_rotation import (
    cycle_consistency_weights,
    robust_rotation_mean,
    spatial_coverage,
)


class MultiCameraRotationRefinementTest(unittest.TestCase):
    def test_consensus_rejects_one_noisy_camera(self):
        time_count, camera_count = 8, 5
        body_delta = Rotation.from_euler("z", 1.0, degrees=True).as_matrix()
        body = integrate(np.eye(3), np.repeat(body_delta[None], time_count - 1, axis=0))
        rig = Rotation.from_euler(
            "xyz",
            [[0, 0, 0], [2, 0, 40], [-2, 0, -40], [0, 1, 90], [0, -1, -90]],
            degrees=True,
        ).as_matrix()
        poses = np.tile(np.eye(4), (time_count, camera_count, 1, 1))
        for time in range(time_count):
            for camera in range(camera_count):
                poses[time, camera, :3, :3] = body[time] @ rig[camera]
        poses[4, 1, :3, :3] @= Rotation.from_euler("x", 8, degrees=True).as_matrix()

        estimated_rig = infer_rig_rotations(poses)
        deltas, _, _ = consensus_deltas(poses, estimated_rig)
        errors = Rotation.from_matrix(
            np.transpose(deltas, (0, 2, 1)) @ body_delta
        ).magnitude()
        self.assertLess(np.degrees(np.median(errors)), 0.1)

    def test_inlier_weighted_rotation_mean_prefers_supported_measurement(self):
        rotations = Rotation.from_euler("z", [1.0, 8.0], degrees=True).as_matrix()
        mean, _, _ = robust_rotation_mean(
            rotations, base_weights=np.array([100.0, 10.0]), sigma=0.2
        )
        angle = Rotation.from_matrix(mean).as_euler("xyz", degrees=True)[2]
        self.assertLess(abs(angle - 1.0), 0.5)

    def test_spatial_coverage_penalizes_clustered_inliers(self):
        clustered = np.array([[10.0, 10.0], [12.0, 11.0], [15.0, 14.0]])
        distributed = np.array(
            [[10.0, 10.0], [90.0, 10.0], [10.0, 90.0], [90.0, 90.0]]
        )
        self.assertLess(
            spatial_coverage(clustered, (100, 100), rows=2, cols=2),
            spatial_coverage(distributed, (100, 100), rows=2, cols=2),
        )

    def test_cycle_consistency_downweights_bad_long_edge(self):
        edge_a = np.array([0, 1, 2, 3, 0, 1, 2])
        edge_b = np.array([1, 2, 3, 4, 2, 3, 4])
        rotations = Rotation.from_euler(
            "z", [1.0, 1.0, 1.0, 1.0, 2.0, 2.05, 12.0], degrees=True
        ).as_matrix()
        weights, diagnostics = cycle_consistency_weights(
            edge_a, edge_b, rotations, np.ones(7), sigma_per_step=0.01
        )
        self.assertEqual(weights[0], 1.0)
        self.assertEqual(weights[1], 1.0)
        self.assertEqual(weights[6], 0.0)
        self.assertEqual(diagnostics["cycle_checked"], 3)
        self.assertEqual(diagnostics["cycle_rejected"], 1)


if __name__ == "__main__":
    unittest.main()
