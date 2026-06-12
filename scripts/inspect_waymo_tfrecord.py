import argparse
from collections import Counter
from pathlib import Path

import tensorflow as tf
from waymo_open_dataset import dataset_pb2


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect contents of a Waymo TFRecord file.")
    parser.add_argument("--tfrecord", required=True, help="Path to a Waymo .tfrecord file.")
    parser.add_argument("--max_frames", type=int, default=3, help="Number of frames to print in detail.")
    return parser.parse_args()


def camera_name(name):
    return dataset_pb2.CameraName.Name.Name(name)


def laser_name(name):
    return dataset_pb2.LaserName.Name.Name(name)


def jpeg_shape(image_bytes):
    image = tf.io.decode_jpeg(image_bytes)
    return int(image.shape[1]), int(image.shape[0])


def main():
    args = parse_args()
    tfrecord_path = Path(args.tfrecord)
    dataset = tf.data.TFRecordDataset(str(tfrecord_path), compression_type="")

    frame_count = 0
    camera_counts = Counter()
    laser_counts = Counter()
    camera_labels_counts = Counter()
    laser_labels = 0

    for frame_idx, data in enumerate(dataset):
        frame = dataset_pb2.Frame()
        frame.ParseFromString(data.numpy())
        frame_count += 1

        for image in frame.images:
            camera_counts[camera_name(image.name)] += 1

        for laser in frame.lasers:
            laser_counts[laser_name(laser.name)] += 1

        for labels in frame.camera_labels:
            camera_labels_counts[camera_name(labels.name)] += 1

        laser_labels += len(frame.laser_labels)

        if frame_idx < args.max_frames:
            print(f"Frame {frame_idx}")
            print(f"  context: {frame.context.name}")
            print(f"  timestamp_micros: {frame.timestamp_micros}")
            print(f"  pose: {'yes' if frame.pose.transform else 'no'}")
            print(f"  images: {len(frame.images)}")
            for image in frame.images:
                width, height = jpeg_shape(image.image)
                print(
                    f"    {camera_name(image.name)}: {width}x{height}, "
                    f"{len(image.image)} bytes"
                )
            print(f"  lasers: {len(frame.lasers)}")
            for laser in frame.lasers:
                print(f"    {laser_name(laser.name)}")
            print(f"  camera_labels: {len(frame.camera_labels)}")
            for labels in frame.camera_labels:
                print(f"    {camera_name(labels.name)}: {len(labels.labels)} labels")
            print(f"  laser_labels: {len(frame.laser_labels)}")
            print(f"  camera_calibrations: {len(frame.context.camera_calibrations)}")
            print(f"  laser_calibrations: {len(frame.context.laser_calibrations)}")

    print()
    print(f"Total frames: {frame_count}")
    print(f"Camera image streams: {dict(camera_counts)}")
    print(f"Laser streams: {dict(laser_counts)}")
    print(f"Camera label streams: {dict(camera_labels_counts)}")
    print(f"Total laser labels: {laser_labels}")


if __name__ == "__main__":
    main()
