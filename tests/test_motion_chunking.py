import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rig_aware.motion import (
    add_preceding_overlap,
    build_turn_aware_core_chunks,
    classify_turn_states,
    merge_low_motion_gaps,
)
from utils.chunking import (
    build_bounded_turn_aware_windows,
    load_chunk_plan,
    load_motion_states,
    save_chunk_plan,
)


class TurnAwareChunkingTest(unittest.TestCase):
    def test_saved_motion_is_the_single_source_for_a_round_trip_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            motion_path = directory / "motion.csv"
            with motion_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["frame", "state"])
                for frame in range(120):
                    writer.writerow([frame, "turn" if 45 <= frame < 55 else "straight"])

            states = load_motion_states(motion_path)
            chunks = build_bounded_turn_aware_windows(states)
            plan_path = directory / "chunk_plan.csv"
            save_chunk_plan(plan_path, chunks)
            loaded = load_chunk_plan(plan_path, len(states))

        self.assertTrue(np.array_equal(states[45:55], np.full(10, "turn")))
        self.assertEqual(loaded, chunks)

    def test_bounded_windows_keep_every_frame_and_never_exceed_50(self):
        states = np.full(240, "linear", dtype="<U6")
        states[20:35] = "turn"
        states[80:180] = "turn"
        windows = build_bounded_turn_aware_windows(
            states,
            linear_size=40,
            turn_size=50,
            max_size=50,
            min_overlap=15,
        )

        self.assertEqual(windows[0]["start"], 0)
        self.assertEqual(windows[-1]["end"], len(states))
        self.assertLessEqual(max(chunk["size"] for chunk in windows), 50)
        for chunk in windows:
            expected_limit = 50 if chunk["kind"] == "turn_centered" else 40
            self.assertEqual(chunk["size"], expected_limit)
        for previous, current in zip(windows, windows[1:]):
            overlap = previous["end"] - current["start"]
            self.assertGreaterEqual(overlap, 15)
            self.assertLessEqual(overlap, 25)

        covered = np.zeros(len(states), dtype=bool)
        for chunk in windows:
            covered[chunk["start"]:chunk["end"]] = True
        self.assertTrue(np.all(covered))

    def test_short_turn_uses_50_timestamps_centered_on_turn(self):
        states = np.full(120, "linear", dtype="<U6")
        states[45:55] = "turn"
        windows = build_bounded_turn_aware_windows(states)
        turn_windows = [chunk for chunk in windows if chunk["kind"] == "turn_centered"]

        self.assertEqual(len(turn_windows), 1)
        self.assertEqual(turn_windows[0]["size"], 50)
        self.assertEqual(turn_windows[0]["turn_centers"], [49])
        self.assertEqual((turn_windows[0]["start"], turn_windows[0]["end"]), (24, 74))

    def test_sequence_07_reproduces_legacy_unbounded_core_plan(self):
        profile_path = (
            Path(__file__).parents[1]
            / "data"
            / "kitti"
            / "sequences"
            / "07"
            / "motion_profile.csv"
        )
        if not profile_path.exists():
            self.skipTest("KITTI sequence 07 motion profile is not available")

        with profile_path.open(encoding="utf-8", newline="") as handle:
            states = np.asarray(
                [row["predicted_state"] for row in csv.DictReader(handle)],
                dtype="<U6",
            )
        chunks = build_turn_aware_core_chunks(states, target_size=50)
        actual = [(chunk["start"], chunk["end"]) for chunk in chunks]
        expected = [
            (0, 57),
            (57, 115),
            (115, 165),
            (165, 228),
            (228, 278),
            (278, 303),
            (303, 354),
            (354, 398),
            (398, 443),
            (443, 493),
            (493, 525),
            (525, 575),
            (575, 632),
            (632, 774),
            (774, 829),
            (829, 884),
            (884, 934),
            (934, 992),
            (992, 1051),
            (1051, 1101),
        ]
        self.assertEqual(actual, expected)

    def test_sequence_07_long_turn_is_tiled_by_fixed_turn_windows(self):
        profile_path = (
            Path(__file__).parents[1]
            / "data"
            / "kitti"
            / "sequences"
            / "07"
            / "motion_profile.csv"
        )
        if not profile_path.exists():
            self.skipTest("KITTI sequence 07 motion profile is not available")

        with profile_path.open(encoding="utf-8", newline="") as handle:
            states = np.asarray(
                [row["predicted_state"] for row in csv.DictReader(handle)],
                dtype="<U6",
            )
        windows = build_bounded_turn_aware_windows(states)
        long_turn_windows = [
            chunk
            for chunk in windows
            if chunk["kind"] == "turn_centered"
            and chunk["end"] > 632
            and chunk["start"] < 774
        ]

        self.assertEqual(max(chunk["size"] for chunk in windows), 50)
        self.assertGreaterEqual(len(long_turn_windows), 3)
        self.assertTrue(all(chunk["size"] == 50 for chunk in long_turn_windows))
        covered = np.zeros(len(states), dtype=bool)
        for chunk in long_turn_windows:
            covered[chunk["start"]:chunk["end"]] = True
        self.assertTrue(np.all(covered[632:774]))

    def test_preceding_overlap_matches_runner_alignment_convention(self):
        states = np.full(120, "linear", dtype="<U6")
        states[45:63] = "turn"
        chunks = build_turn_aware_core_chunks(states, target_size=50)
        ranges = add_preceding_overlap(chunks, overlap=10)

        self.assertEqual(chunks[0]["start"], 0)
        self.assertEqual(chunks[-1]["end"], len(states))
        for previous, current in zip(ranges, ranges[1:]):
            self.assertEqual(previous[1] - current[0], 10)

    def test_turn_hysteresis_rejects_single_frame_spike(self):
        scores = np.zeros(12, dtype=np.float64)
        scores[3] = 1.0
        states, intervals = classify_turn_states(
            scores,
            enter_threshold=0.7,
            exit_threshold=0.35,
            enter_frames=2,
            exit_frames=2,
        )
        self.assertEqual(intervals, [])
        self.assertTrue(np.all(states == "linear"))

    def test_turn_hysteresis_rejects_short_motion_burst(self):
        scores = np.zeros(30, dtype=np.float64)
        scores[5:9] = 1.0
        scores[15:25] = 1.0
        states, intervals = classify_turn_states(
            scores,
            enter_threshold=0.5,
            exit_threshold=0.25,
            enter_frames=2,
            exit_frames=2,
            min_turn_frames=8,
        )

        self.assertEqual(intervals, [(15, 25)])
        self.assertTrue(np.all(states[5:9] == "linear"))
        self.assertTrue(np.all(states[15:25] == "turn"))

    def test_low_motion_gap_between_turns_is_protected_without_dropping_frames(self):
        states = np.full(20, "linear", dtype="<U6")
        states[2:6] = "turn"
        states[14:18] = "turn"
        parallax = np.full(20, 5.0, dtype=np.float64)
        parallax[6:14] = 0.2

        merged, filled = merge_low_motion_gaps(
            states,
            parallax,
            max_median_parallax=1.0,
            max_gap_frames=10,
        )

        self.assertEqual(filled, [(6, 14, 0.2)])
        self.assertTrue(np.all(merged[2:18] == "turn"))
        self.assertEqual(len(merged), len(states))


if __name__ == "__main__":
    unittest.main()
