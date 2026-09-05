import unittest

import numpy as np

from rig_aware.data import (
    _build_pose_graph_edges,
    _build_relative_rig_edges,
    _robust_pose_average,
)


class RelativeRigDataTest(unittest.TestCase):
    def test_edges_only_pair_observations_from_the_same_chunk(self):
        identity = np.eye(3, dtype=np.float64)
        observations = []
        for chunk_idx, offset in ((0, 0.0), (1, 10.0)):
            observations.extend(
                [
                    {
                        "chunk_idx": chunk_idx,
                        "time_idx": 0,
                        "camera_idx": 0,
                        "rotation": identity,
                        "center": np.array([offset, 0.0, 0.0]),
                    },
                    {
                        "chunk_idx": chunk_idx,
                        "time_idx": 0,
                        "camera_idx": 1,
                        "rotation": identity,
                        "center": np.array([offset + 1.0, 0.0, 0.0]),
                    },
                ]
            )

        edges = _build_relative_rig_edges(observations, reference_camera_idx=0)

        np.testing.assert_array_equal(edges[0], np.array([0, 1]))
        np.testing.assert_allclose(edges[5] - edges[3], np.array([[1.0, 0.0, 0.0]] * 2))

    def test_robust_multicamera_average_rejects_pose_outlier(self):
        identity = np.eye(3, dtype=np.float64)
        outlier_rotation = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        rotations = np.stack([identity, identity, identity, outlier_rotation])
        centers = np.array(
            [[1.0, 0.0, 0.0], [1.01, 0.0, 0.0], [0.99, 0.0, 0.0], [20.0, 5.0, 0.0]]
        )

        rotation, center, weights = _robust_pose_average(
            rotations, centers, rotation_sigma=0.1, translation_sigma=0.5, iterations=8
        )

        np.testing.assert_allclose(rotation, identity, atol=2e-3)
        np.testing.assert_allclose(center, np.array([1.0, 0.0, 0.0]), atol=2e-2)
        self.assertLess(weights[-1], weights[0] * 0.01)

    def test_pose_graph_aggregates_multicamera_relative_motion(self):
        identity = np.eye(3, dtype=np.float64)
        observations = []
        for camera_idx, noise in ((0, 0.0), (1, 0.02)):
            for time_idx in (0, 1):
                observations.append(
                    {
                        "chunk_idx": 0,
                        "camera_idx": camera_idx,
                        "time_idx": time_idx,
                        "global_rotation_init": identity,
                        "global_center_init": np.array([float(time_idx) + noise, float(camera_idx), 0.0]),
                        "confidence": 1.0,
                    }
                )
        edges = _build_pose_graph_edges(
            observations,
            [identity, identity],
            [np.zeros(3), np.array([0.0, 1.0, 0.0])],
            {"pose_graph_deltas": [1], "pose_graph_full_support": 2},
        )

        np.testing.assert_array_equal(edges[0], np.array([0]))
        np.testing.assert_array_equal(edges[1], np.array([1]))
        np.testing.assert_allclose(edges[2][0], identity, atol=1e-8)
        np.testing.assert_allclose(edges[3][0], np.array([1.0, 0.0, 0.0]), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
