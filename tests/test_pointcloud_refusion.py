import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from rig_aware.refusion import transform_frame_points


class PointCloudRefusionTest(unittest.TestCase):
    def test_points_follow_camera_pose_correction(self):
        old = np.eye(4)
        old[:3, 3] = [1, 0, 0]
        new = np.eye(4)
        new[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        new[:3, 3] = [0, 2, 0]
        points = np.array([[[2.0, 0.0, 0.0]]])
        transformed = transform_frame_points(points, old, new)
        np.testing.assert_allclose(transformed[0, 0], [0, 3, 0], atol=1e-8)

    def test_chunk_scale_is_applied_in_camera_coordinates(self):
        old = np.eye(4)
        old[:3, 3] = [1, 0, 0]
        new = np.eye(4)
        new[:3, 3] = [0, 2, 0]
        points = np.array([[[2.0, 0.0, 0.0]]])
        transformed = transform_frame_points(points, old, new, scale=2.0)
        np.testing.assert_allclose(transformed[0, 0], [2, 2, 0], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
