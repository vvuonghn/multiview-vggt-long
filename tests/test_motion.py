import numpy as np

from utils.motion import (
    PairMotion,
    classify_states_from_trajectory,
    rotation_window_angles,
    trajectory_geometry,
)


def test_trajectory_geometry_adapts_to_sequence_shorter_than_full_window():
    theta = np.linspace(0.0, np.pi / 3.0, 40)
    centers = np.column_stack((np.sin(theta), np.zeros(40), np.cos(theta)))

    angles, _, _ = trajectory_geometry(centers, 5, 5, 7)

    assert np.any(angles < 180.0)
    assert angles[20] < 170.0


def test_rotation_cue_detects_broad_turn_when_translation_looks_straight():
    motions = []
    radians_per_frame = np.deg2rad(2.0)
    rotation = np.array(
        [
            [np.cos(radians_per_frame), 0.0, np.sin(radians_per_frame)],
            [0.0, 1.0, 0.0],
            [-np.sin(radians_per_frame), 0.0, np.cos(radians_per_frame)],
        ]
    )
    for frame in range(40):
        motions.append(
            PairMotion(
                rotation=np.eye(3) if frame == 0 else rotation,
                translation_direction=np.array([0.0, 0.0, 1.0]),
                matches=100,
                inliers=90,
                inlier_ratio=0.9,
                parallax_percent=1.0,
                valid=frame > 0,
            )
        )

    rotation_angles = rotation_window_angles(motions, 5, 5)
    states = classify_states_from_trajectory(
        np.full(40, 180.0),
        np.full(40, 1.0),
        np.full(40, 2.0),
        150.0,
        0.35,
        0.8,
        4,
        2,
        rotation_angles,
    )

    assert np.all(states[8:32] == "turn")
