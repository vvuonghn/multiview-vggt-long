import unittest

from utils.chunking import build_timestep_chunks, shared_local_indices


class ChunkingTest(unittest.TestCase):
    def test_continuous_mode_preserves_boundary_overlap(self):
        chunks = build_timestep_chunks(total=24, size=12, overlap=6, mode="continuous")
        self.assertEqual(chunks[0], list(range(12)))
        self.assertEqual(chunks[1], list(range(6, 18)))
        self.assertEqual(sorted(set(chunks[0]) & set(chunks[1])), list(range(6, 12)))

    def test_non_continuous_12_6_uses_rolling_hybrid_anchors(self):
        chunks = build_timestep_chunks(total=40, size=12, overlap=6, mode="non_continuous")
        self.assertEqual(
            chunks,
            [
                list(range(12)),
                [2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
                [8, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
                [14, 17, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
                [20, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35],
                [26, 29, 32, 33, 34, 35, 36, 37, 38, 39],
            ],
        )
        self.assertEqual(sorted(set().union(*(set(chunk) for chunk in chunks))), list(range(40)))
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(len(set(previous) & set(current)), 6)

    def test_non_continuous_short_tail_keeps_sparse_overlap(self):
        chunks = build_timestep_chunks(total=20, size=12, overlap=6, mode="non_continuous")
        self.assertEqual(chunks[0], list(range(12)))
        self.assertEqual(chunks[1], [2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
        self.assertEqual(chunks[2], [8, 11, 14, 15, 16, 17, 18, 19])
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(len(set(previous) & set(current)), 6)

    def test_non_continuous_supports_other_overlap_ratios(self):
        chunks = build_timestep_chunks(total=30, size=12, overlap=4, mode="non_continuous")
        self.assertEqual(chunks[0], list(range(12)))
        self.assertEqual(len(set(chunks[0]) & set(chunks[1])), 4)
        self.assertEqual(chunks[1][-8:], list(range(12, 20)))

    def test_shared_indices_pair_same_observation(self):
        chunk_a = [0, 1, 3, 4, 6, 7]
        chunk_b = [1, 2, 4, 5, 7, 8]
        local_a, local_b = shared_local_indices(chunk_a, chunk_b)
        self.assertEqual(local_a, [1, 3, 5])
        self.assertEqual(local_b, [0, 2, 4])

    def test_alias_is_accepted(self):
        canonical = build_timestep_chunks(20, 8, 4, "non_continuous")
        alias = build_timestep_chunks(20, 8, 4, "non-continuous")
        self.assertEqual(canonical, alias)


if __name__ == "__main__":
    unittest.main()
