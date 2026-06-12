import argparse
from pathlib import Path

import tensorflow as tf
from waymo_open_dataset import dataset_pb2


CAMERA_NAMES = {
    "ALL": None,
    "UNKNOWN": dataset_pb2.CameraName.UNKNOWN,
    "FRONT": dataset_pb2.CameraName.FRONT,
    "FRONT_LEFT": dataset_pb2.CameraName.FRONT_LEFT,
    "FRONT_RIGHT": dataset_pb2.CameraName.FRONT_RIGHT,
    "SIDE_LEFT": dataset_pb2.CameraName.SIDE_LEFT,
    "SIDE_RIGHT": dataset_pb2.CameraName.SIDE_RIGHT,
}

CAMERA_DIR_NAMES = {
    dataset_pb2.CameraName.FRONT: "front",
    dataset_pb2.CameraName.FRONT_LEFT: "front_left",
    dataset_pb2.CameraName.FRONT_RIGHT: "front_right",
    dataset_pb2.CameraName.SIDE_LEFT: "side_left",
    dataset_pb2.CameraName.SIDE_RIGHT: "side_right",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Extract camera images from Waymo TFRecord files.")
    parser.add_argument("--tfrecord", required=True, help="Path to a Waymo .tfrecord file.")
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Root output directory. Images are written to out_dir/<segment-id>/image/<camera>/.",
    )
    parser.add_argument(
        "--camera",
        default="ALL",
        choices=sorted(CAMERA_NAMES.keys()),
        help="Camera stream to extract, or ALL for all 5 camera views.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of frames to extract.")
    return parser.parse_args()


def main():
    args = parse_args()
    tfrecord_path = Path(args.tfrecord)
    segment_id = tfrecord_path.stem
    image_root = Path(args.out_dir) / segment_id / "image"
    camera_id = CAMERA_NAMES[args.camera]
    camera_ids = list(CAMERA_DIR_NAMES.keys()) if camera_id is None else [camera_id]
    for cam_id in camera_ids:
        (image_root / CAMERA_DIR_NAMES[cam_id]).mkdir(parents=True, exist_ok=True)

    dataset = tf.data.TFRecordDataset(str(tfrecord_path), compression_type="")

    saved = {cam_id: 0 for cam_id in camera_ids}
    for frame_idx, data in enumerate(dataset):
        frame = dataset_pb2.Frame()
        frame.ParseFromString(data.numpy())

        images_by_camera = {img.name: img for img in frame.images}
        for cam_id in camera_ids:
            image = images_by_camera.get(cam_id)
            if image is None:
                continue

            camera_dir = image_root / CAMERA_DIR_NAMES[cam_id]
            out_path = camera_dir / f"{saved[cam_id]:06d}.jpg"
            out_path.write_bytes(image.image)
            saved[cam_id] += 1

        if args.limit is not None and max(saved.values()) >= args.limit:
            break

    for cam_id in camera_ids:
        print(f"Saved {saved[cam_id]} {CAMERA_DIR_NAMES[cam_id]} images to {image_root / CAMERA_DIR_NAMES[cam_id]}")


if __name__ == "__main__":
    main()
