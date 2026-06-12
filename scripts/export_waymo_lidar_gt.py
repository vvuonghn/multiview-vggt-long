import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2
from waymo_open_dataset.utils import frame_utils


LASER_NAMES = {
    "TOP": dataset_pb2.LaserName.TOP,
    "FRONT": dataset_pb2.LaserName.FRONT,
    "SIDE_LEFT": dataset_pb2.LaserName.SIDE_LEFT,
    "SIDE_RIGHT": dataset_pb2.LaserName.SIDE_RIGHT,
    "REAR": dataset_pb2.LaserName.REAR,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Export Waymo LiDAR points in world coordinates.")
    parser.add_argument("--tfrecord", required=True, help="Path to a Waymo .tfrecord file.")
    parser.add_argument("--out", required=True, help="Output PLY path.")
    parser.add_argument("--laser", default="TOP", choices=sorted(LASER_NAMES.keys()))
    parser.add_argument("--frame_stride", type=int, default=1, help="Use every Nth frame.")
    parser.add_argument("--voxel_size", type=float, default=0.05, help="Voxel downsample size in meters. Use 0 to disable.")
    parser.add_argument("--max_points", type=int, default=2_000_000, help="Randomly sample at most this many points.")
    return parser.parse_args()


def voxel_downsample(points, voxel_size):
    if voxel_size <= 0 or len(points) == 0:
        return points
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(indices)]


def sample_points(points, max_points):
    if max_points <= 0 or len(points) <= max_points:
        return points
    rng = np.random.default_rng(42)
    indices = rng.choice(len(points), size=max_points, replace=False)
    return points[indices]


def save_ply_xyz(points, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    points = points.astype(np.float32, copy=False)
    colors = np.full((len(points), 3), 180, dtype=np.uint8)

    with output_path.open("wb") as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {len(points)}\n".encode())
        f.write(b"property float x\n")
        f.write(b"property float y\n")
        f.write(b"property float z\n")
        f.write(b"property uchar red\n")
        f.write(b"property uchar green\n")
        f.write(b"property uchar blue\n")
        f.write(b"end_header\n")
        vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        vertex["x"] = points[:, 0]
        vertex["y"] = points[:, 1]
        vertex["z"] = points[:, 2]
        vertex["r"] = colors[:, 0]
        vertex["g"] = colors[:, 1]
        vertex["b"] = colors[:, 2]
        vertex.tofile(f)


def parse_range_image_and_camera_projection(frame):
    range_images = {}
    camera_projections = {}
    range_image_top_pose = dataset_pb2.MatrixFloat()

    for laser in frame.lasers:
        if laser.ri_return1.range_image_compressed:
            range_image_tensor = tf.io.decode_compressed(laser.ri_return1.range_image_compressed, "ZLIB")
            range_image = dataset_pb2.MatrixFloat()
            range_image.ParseFromString(range_image_tensor.numpy())
            range_images[laser.name] = [range_image]

            if laser.name == dataset_pb2.LaserName.TOP:
                top_pose_tensor = tf.io.decode_compressed(laser.ri_return1.range_image_pose_compressed, "ZLIB")
                range_image_top_pose = dataset_pb2.MatrixFloat()
                range_image_top_pose.ParseFromString(top_pose_tensor.numpy())

            camera_projection_tensor = tf.io.decode_compressed(laser.ri_return1.camera_projection_compressed, "ZLIB")
            camera_projection = dataset_pb2.MatrixInt32()
            camera_projection.ParseFromString(camera_projection_tensor.numpy())
            camera_projections[laser.name] = [camera_projection]

        if laser.ri_return2.range_image_compressed:
            range_image_tensor = tf.io.decode_compressed(laser.ri_return2.range_image_compressed, "ZLIB")
            range_image = dataset_pb2.MatrixFloat()
            range_image.ParseFromString(range_image_tensor.numpy())
            range_images[laser.name].append(range_image)

            camera_projection_tensor = tf.io.decode_compressed(laser.ri_return2.camera_projection_compressed, "ZLIB")
            camera_projection = dataset_pb2.MatrixInt32()
            camera_projection.ParseFromString(camera_projection_tensor.numpy())
            camera_projections[laser.name].append(camera_projection)

    return range_images, camera_projections, range_image_top_pose


def main():
    args = parse_args()
    laser_id = LASER_NAMES[args.laser]
    dataset = tf.data.TFRecordDataset(str(args.tfrecord), compression_type="")
    all_points = []

    for frame_idx, data in enumerate(dataset):
        if frame_idx % args.frame_stride != 0:
            continue

        frame = dataset_pb2.Frame()
        frame.ParseFromString(data.numpy())
        range_images, camera_projections, range_image_top_pose = parse_range_image_and_camera_projection(frame)
        points_by_laser, _ = frame_utils.convert_range_image_to_point_cloud(
            frame, range_images, camera_projections, range_image_top_pose
        )
        calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
        laser_points = None
        for calibration, points in zip(calibrations, points_by_laser):
            if calibration.name == laser_id:
                laser_points = points[:, :3]
                break
        if laser_points is None or len(laser_points) == 0:
            continue

        pose = np.asarray(frame.pose.transform, dtype=np.float64).reshape(4, 4)
        points_h = np.concatenate([laser_points, np.ones((len(laser_points), 1), dtype=laser_points.dtype)], axis=1)
        world_points = (points_h @ pose.T)[:, :3]
        all_points.append(world_points.astype(np.float32))
        if len(all_points) % 10 == 0:
            print(f"Processed {len(all_points)} selected frames, latest frame index {frame_idx}")

    if not all_points:
        raise RuntimeError(f"No {args.laser} LiDAR points found in {args.tfrecord}")

    points = np.concatenate(all_points, axis=0)
    print(f"Loaded {len(points)} {args.laser} LiDAR world points")
    points = voxel_downsample(points, args.voxel_size)
    print(f"After voxel downsample: {len(points)} points")
    points = sample_points(points, args.max_points)
    print(f"After max_points sampling: {len(points)} points")
    save_ply_xyz(points, args.out)
    print(f"Saved GT point cloud to {args.out}")


if __name__ == "__main__":
    main()
