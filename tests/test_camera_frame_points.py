import torch

from rig_aware.model import camera_frame_points


def test_identity_camera_frame_points():
    center = torch.tensor([[1.0, 2.0, 3.0]])
    rotation = torch.eye(3).unsqueeze(0)
    points = camera_frame_points(center, rotation, axis_length=2.0)
    expected = torch.tensor(
        [[[1.0, 2.0, 3.0], [3.0, 2.0, 3.0], [1.0, 4.0, 3.0], [1.0, 2.0, 5.0]]]
    )
    torch.testing.assert_close(points, expected)


def test_camera_frame_points_preserve_batch_shape():
    center = torch.zeros(2, 5, 3)
    rotation = torch.eye(3).expand(2, 5, 3, 3)
    assert camera_frame_points(center, rotation).shape == (2, 5, 4, 3)
