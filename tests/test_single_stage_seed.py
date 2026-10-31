"""Smoke tests for closed-form seeds in the single-stage joint pipeline."""
import unittest

import numpy as np

from rig_aware.data import _single_stage_initial_sim3


class FakeRunner:
    def _overlap_local_indices(self, chunk_idx):
        return np.array([0]), np.array([0])


class SingleStageSeedTest(unittest.TestCase):
    def test_two_chunks_recover_known_sim3_without_sequential_optimizer(self):
        rng = np.random.default_rng(13)
        points_a = rng.normal(size=(1, 8, 8, 3))
        # The pointmap in chunk B is expressed in a different local gauge:
        # x_a = 2 * x_b + [1, -2, 3].
        shift = np.array([1., -2., 3.])
        points_b = (points_a - shift) / 2.
        chunks = [
            {"idx": 0, "data": {"world_points": points_a, "world_points_conf": np.ones((1, 8, 8))}},
            {"idx": 1, "data": {"world_points": points_b, "world_points_conf": np.ones((1, 8, 8))}},
        ]
        init = _single_stage_initial_sim3(FakeRunner(), chunks, {"seed": 1, "single_stage_seed_points": 64})
        self.assertEqual(len(init), 2)
        scale, rotation, translation = init[1]
        self.assertAlmostEqual(scale, 2., places=6)
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(translation, shift, atol=1e-6)

    def test_missing_overlap_is_a_clear_error(self):
        data = {"world_points": np.zeros((1, 2, 2, 3)), "world_points_conf": np.zeros((1, 2, 2))}
        chunks = [{"idx": i, "data": data} for i in range(2)]
        with self.assertRaisesRegex(ValueError, "overlap point"):
            _single_stage_initial_sim3(FakeRunner(), chunks, {"seed": 1, "single_stage_seed_points": 4})


if __name__ == "__main__":
    unittest.main()
