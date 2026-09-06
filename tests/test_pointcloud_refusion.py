import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.refuse_pointcloud_with_refined_poses import transform_frame_points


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


if __name__ == "__main__":
    unittest.main()
