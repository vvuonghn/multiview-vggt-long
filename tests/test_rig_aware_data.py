import unittest

import numpy as np

from rig_aware.data import _build_relative_rig_edges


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
        np.testing.assert_array_equal(edges[1], np.array([0, 0]))
        np.testing.assert_array_equal(edges[2], np.array([1, 1]))
        np.testing.assert_allclose(edges[6] - edges[4], np.array([[1.0, 0.0, 0.0]] * 2))

    def test_five_cameras_create_all_ten_unique_undirected_pairs(self):
        identity = np.eye(3, dtype=np.float64)
        observations = [
            {
                "chunk_idx": 0,
                "time_idx": 0,
                "camera_idx": camera_idx,
                "rotation": identity,
                "center": np.array([float(camera_idx), 0.0, 0.0]),
            }
            for camera_idx in range(5)
        ]

        edges = _build_relative_rig_edges(observations)
        pairs = list(zip(edges[1].tolist(), edges[2].tolist()))

        self.assertEqual(len(pairs), 10)
        self.assertEqual(len(set(pairs)), 10)
        self.assertTrue(all(camera_a < camera_b for camera_a, camera_b in pairs))
        self.assertEqual(
            set(pairs),
            {
                (0, 1), (0, 2), (0, 3), (0, 4),
                (1, 2), (1, 3), (1, 4),
                (2, 3), (2, 4),
                (3, 4),
            },
        )


if __name__ == "__main__":
    unittest.main()
