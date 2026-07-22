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
        np.testing.assert_allclose(edges[5] - edges[3], np.array([[1.0, 0.0, 0.0]] * 2))


if __name__ == "__main__":
    unittest.main()
