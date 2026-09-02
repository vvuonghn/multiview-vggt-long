import tempfile
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d

from scripts.eval_vis_pcd_traj import write_trajectory_camera_ply


class TrajectoryVisualizationTest(unittest.TestCase):
    def test_ply_is_compact_binary_two_color_camera_pose_mesh(self):
        gt = np.tile(np.eye(4, dtype=np.float64), (2, 1, 1))
        pred = gt.copy()
        gt[1, 0, 3] = 1.0
        pred[:, 1, 3] = 0.1
        pred[1, 0, 3] = 1.0

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "trajectory.ply"
            write_trajectory_camera_ply(gt, pred, str(output_path), camera_scale=0.2)
            mesh = o3d.io.read_triangle_mesh(str(output_path))

            with output_path.open("rb") as ply_file:
                header = ply_file.read(256)

        self.assertIn(b"format binary_little_endian 1.0", header)
        self.assertGreater(len(mesh.vertices), 0)
        self.assertGreater(len(mesh.triangles), 0)
        self.assertLess(len(mesh.vertices), 1000)
        self.assertLess(len(mesh.triangles), 1000)
        colors = np.asarray(mesh.vertex_colors)
        self.assertEqual(len(np.unique(np.round(colors, decimals=5), axis=0)), 2)


if __name__ == "__main__":
    unittest.main()
