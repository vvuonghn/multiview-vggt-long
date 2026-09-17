import math

import numpy as np

from loop_utils.sim3utils import constrain_alignment_scale


def test_scale_constraint_clips_log_scale_and_refits_centroids():
    source = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    target = np.array([[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    weights = np.ones(2)
    rotation = np.eye(3)
    config = {"Model": {"sim3_max_log_scale_step": 0.02}}

    scale, translation = constrain_alignment_scale(
        0.5, rotation, np.zeros(3), source, target, weights, config
    )

    assert math.isclose(scale, math.exp(-0.02), rel_tol=1e-12)
    transformed_center = scale * source.mean(axis=0) + translation
    np.testing.assert_allclose(transformed_center, target.mean(axis=0), atol=1e-12)


def test_scale_constraint_is_disabled_by_default():
    scale, translation = constrain_alignment_scale(
        0.5,
        np.eye(3),
        np.zeros(3),
        np.zeros((1, 3)),
        np.ones((1, 3)),
        np.ones(1),
        {"Model": {}},
    )
    assert scale == 0.5
    np.testing.assert_array_equal(translation, np.zeros(3))
