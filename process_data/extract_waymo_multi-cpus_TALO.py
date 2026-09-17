"""Frame/output-task multi-process Waymo extractor for the TALO layout.

This keeps the output format from ``dataset/extract_waymo.py`` but parallelizes
inside each tfrecord. For every sampled frame, separate tasks are submitted for
``images``, ``calib``, ``lidar``, and ``dynamic_masks``. With ``--workers 12``,
up to 12 of those tasks can run at the same time.
"""

import argparse
import multiprocessing as mp
import os
import shutil
import time
import zipfile
from io import BytesIO
from glob import glob
from os.path import join

from tqdm import tqdm

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:
    from waymo_open_dataset import dataset_pb2
except ImportError:
    raise ImportError(
        'Please run "pip install waymo-open-dataset-tf-2-6-0" '
        ">1.4.5 to install the official devkit first."
    )

import numpy as np
import tensorflow as tf
from PIL import Image
from waymo_open_dataset.utils import box_utils, range_image_utils, transform_utils

try:
    # Official wheels expose camera ops under the public package path.
    from waymo_open_dataset.camera.ops import py_camera_model_ops
except ImportError:
    # Vendored Waymo source trees may still use the older internal namespace.
    from waymo_open_dataset.wdl_limited.camera.ops import py_camera_model_ops


_WORKER_PROCESSOR = None
_WORKER_DATASET_PB2 = None


WAYMO_CLASSES = ["unknown", "Vehicle", "Pedestrian", "Sign", "Cyclist"]
WAYMO_DYNAMIC_CLASSES = ["Vehicle", "Pedestrian", "Cyclist"]
WAYMO_HUMAN_CLASSES = ["Pedestrian", "Cyclist"]
WAYMO_VEHICLE_CLASSES = ["Vehicle"]

OPENCV2DATASET = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
)


def parse_range_image_and_camera_projection(frame):
    range_images = {}
    camera_projections = {}
    seg_labels = {}
    range_image_top_pose = dataset_pb2.MatrixFloat()
    for laser in frame.lasers:
        if len(laser.ri_return1.range_image_compressed) > 0:
            range_image_str_tensor = tf.io.decode_compressed(
                laser.ri_return1.range_image_compressed, "ZLIB"
            )
            ri = dataset_pb2.MatrixFloat()
            ri.ParseFromString(range_image_str_tensor.numpy())
            range_images[laser.name] = [ri]

            if laser.name == dataset_pb2.LaserName.TOP:
                range_image_top_pose_str_tensor = tf.io.decode_compressed(
                    laser.ri_return1.range_image_pose_compressed, "ZLIB"
                )
                range_image_top_pose = dataset_pb2.MatrixFloat()
                range_image_top_pose.ParseFromString(
                    range_image_top_pose_str_tensor.numpy()
                )

            camera_projection_str_tensor = tf.io.decode_compressed(
                laser.ri_return1.camera_projection_compressed, "ZLIB"
            )
            cp = dataset_pb2.MatrixInt32()
            cp.ParseFromString(camera_projection_str_tensor.numpy())
            camera_projections[laser.name] = [cp]

            if len(laser.ri_return1.segmentation_label_compressed) > 0:
                seg_label_str_tensor = tf.io.decode_compressed(
                    laser.ri_return1.segmentation_label_compressed, "ZLIB"
                )
                seg_label = dataset_pb2.MatrixInt32()
                seg_label.ParseFromString(seg_label_str_tensor.numpy())
                seg_labels[laser.name] = [seg_label]

        if len(laser.ri_return2.range_image_compressed) > 0:
            range_image_str_tensor = tf.io.decode_compressed(
                laser.ri_return2.range_image_compressed, "ZLIB"
            )
            ri = dataset_pb2.MatrixFloat()
            ri.ParseFromString(range_image_str_tensor.numpy())
            range_images[laser.name].append(ri)

            camera_projection_str_tensor = tf.io.decode_compressed(
                laser.ri_return2.camera_projection_compressed, "ZLIB"
            )
            cp = dataset_pb2.MatrixInt32()
            cp.ParseFromString(camera_projection_str_tensor.numpy())
            camera_projections[laser.name].append(cp)

            if len(laser.ri_return2.segmentation_label_compressed) > 0:
                seg_label_str_tensor = tf.io.decode_compressed(
                    laser.ri_return2.segmentation_label_compressed, "ZLIB"
                )
                seg_label = dataset_pb2.MatrixInt32()
                seg_label.ParseFromString(seg_label_str_tensor.numpy())
                seg_labels[laser.name].append(seg_label)

    return range_images, camera_projections, seg_labels, range_image_top_pose


def project_vehicle_to_image(vehicle_pose, calibration, points):
    pose_matrix = np.array(vehicle_pose.transform).reshape(4, 4)
    world_points = np.zeros_like(points)
    for i, point in enumerate(points):
        cx, cy, cz, _ = np.matmul(pose_matrix, [*point, 1])
        world_points[i] = (cx, cy, cz)

    extrinsic = tf.reshape(
        tf.constant(list(calibration.extrinsic.transform), dtype=tf.float32), [4, 4]
    )
    intrinsic = tf.constant(list(calibration.intrinsic), dtype=tf.float32)
    metadata = tf.constant(
        [
            calibration.width,
            calibration.height,
            dataset_pb2.CameraCalibration.GLOBAL_SHUTTER,
        ],
        dtype=tf.int32,
    )
    camera_image_metadata = list(vehicle_pose.transform) + [0.0] * 10
    return py_camera_model_ops.world_to_image(
        extrinsic, intrinsic, metadata, camera_image_metadata, world_points
    ).numpy()


def compute_range_image_cartesian(
    range_image_polar,
    extrinsic,
    pixel_pose=None,
    frame_pose=None,
    dtype=tf.float32,
    scope=None,
):
    range_image_polar_dtype = range_image_polar.dtype
    range_image_polar = tf.cast(range_image_polar, dtype=dtype)
    extrinsic = tf.cast(extrinsic, dtype=dtype)
    if pixel_pose is not None:
        pixel_pose = tf.cast(pixel_pose, dtype=dtype)
    if frame_pose is not None:
        frame_pose = tf.cast(frame_pose, dtype=dtype)

    with tf.compat.v1.name_scope(
        scope,
        "ComputeRangeImageCartesian",
        [range_image_polar, extrinsic, pixel_pose, frame_pose],
    ):
        azimuth, inclination, range_image_range = tf.unstack(range_image_polar, axis=-1)
        cos_azimuth = tf.cos(azimuth)
        sin_azimuth = tf.sin(azimuth)
        cos_incl = tf.cos(inclination)
        sin_incl = tf.sin(inclination)

        x = cos_azimuth * cos_incl * range_image_range
        y = sin_azimuth * cos_incl * range_image_range
        z = sin_incl * range_image_range
        range_image_points = tf.stack([x, y, z], -1)
        range_image_origins = tf.zeros_like(range_image_points)

        rotation = extrinsic[..., 0:3, 0:3]
        translation = tf.expand_dims(tf.expand_dims(extrinsic[..., 0:3, 3], 1), 1)
        range_image_points = (
            tf.einsum("bkr,bijr->bijk", rotation, range_image_points) + translation
        )
        range_image_origins = (
            tf.einsum("bkr,bijr->bijk", rotation, range_image_origins) + translation
        )
        if pixel_pose is not None:
            pixel_pose_rotation = pixel_pose[..., 0:3, 0:3]
            pixel_pose_translation = pixel_pose[..., 0:3, 3]
            range_image_points = (
                tf.einsum("bhwij,bhwj->bhwi", pixel_pose_rotation, range_image_points)
                + pixel_pose_translation
            )
            range_image_origins = (
                tf.einsum("bhwij,bhwj->bhwi", pixel_pose_rotation, range_image_origins)
                + pixel_pose_translation
            )

            if frame_pose is None:
                raise ValueError("frame_pose must be set when pixel_pose is set.")
            world_to_vehicle = tf.linalg.inv(frame_pose)
            world_to_vehicle_rotation = world_to_vehicle[:, 0:3, 0:3]
            world_to_vehicle_translation = world_to_vehicle[:, 0:3, 3]
            range_image_points = (
                tf.einsum(
                    "bij,bhwj->bhwi", world_to_vehicle_rotation, range_image_points
                )
                + world_to_vehicle_translation[:, tf.newaxis, tf.newaxis, :]
            )
            range_image_origins = (
                tf.einsum(
                    "bij,bhwj->bhwi", world_to_vehicle_rotation, range_image_origins
                )
                + world_to_vehicle_translation[:, tf.newaxis, tf.newaxis, :]
            )

        return (
            tf.cast(range_image_points, dtype=range_image_polar_dtype),
            tf.cast(range_image_origins, dtype=range_image_polar_dtype),
        )


def extract_point_cloud_from_range_image(
    range_image,
    extrinsic,
    inclination,
    pixel_pose=None,
    frame_pose=None,
    dtype=tf.float32,
    scope=None,
):
    with tf.compat.v1.name_scope(
        scope,
        "ExtractPointCloudFromRangeImage",
        [range_image, extrinsic, inclination, pixel_pose, frame_pose],
    ):
        range_image_polar = range_image_utils.compute_range_image_polar(
            range_image, extrinsic, inclination, dtype=dtype
        )
        points_cartesian, origins_cartesian = compute_range_image_cartesian(
            range_image_polar,
            extrinsic,
            pixel_pose=pixel_pose,
            frame_pose=frame_pose,
            dtype=dtype,
        )
        return origins_cartesian, points_cartesian


class WaymoProcessor:
    def __init__(
        self,
        load_dir,
        save_dir,
        process_keys=None,
        workers=64,
    ):
        if process_keys is None:
            process_keys = ["images", "lidar", "calib", "dynamic_masks"]
        self.filter_no_label_zone_points = True
        self.selected_waymo_locations = None
        self.save_track_id = False
        self.process_keys = process_keys
        print("will process keys: ", self.process_keys)

        if int(tf.__version__.split(".")[0]) < 2:
            tf.enable_eager_execution()

        self.cam_list = [
            "FRONT",
            "FRONT_LEFT",
            "FRONT_RIGHT",
            "SIDE_LEFT",
            "SIDE_RIGHT",
        ]
        self.lidar_list = ["TOP", "FRONT", "SIDE_LEFT", "SIDE_RIGHT", "REAR"]
        self.load_dir = load_dir
        self.save_dir = save_dir
        self.workers = int(workers)
        self.tfrecord_pathnames = sorted(glob(join(self.load_dir, "*.tfrecord")))
        self.scene_name = [
            f"{name.split('-')[1].split('_')[0]}"
            for name in sorted(os.listdir(self.load_dir))
            if name.endswith(".tfrecord")
        ]

    def __len__(self):
        return len(self.tfrecord_pathnames)

    def save_image(self, frame, file_name, frame_idx):
        for img in frame.images:
            img_path = join(
                self.save_dir,
                f"{file_name}/image/{self.cam_list[img.name - 1]}/{str(frame_idx).zfill(3)}.jpg",
            )
            with open(img_path, "wb") as fp:
                fp.write(img.image)

    def save_calib(self, frame, file_name, frame_idx):
        ego2world = np.array(frame.pose.transform).reshape(4, 4)
        for camera in frame.context.camera_calibrations:
            cam2ego = np.array(camera.extrinsic.transform).reshape(4, 4) @ OPENCV2DATASET
            cam2world = ego2world @ cam2ego
            fx, fy, cx, cy = list(camera.intrinsic)[:4]
            intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            np.savetxt(
                join(
                    self.save_dir,
                    f"{file_name}/cam2world/{self.cam_list[camera.name - 1]}/{str(frame_idx).zfill(3)}.txt",
                ),
                cam2world,
            )
            np.savetxt(
                join(self.save_dir, f"{file_name}/intrinsic/{self.cam_list[camera.name - 1]}.txt"),
                intrinsic,
            )

    def save_lidar(self, frame, file_name, frame_idx):
        range_images, _, _, range_image_top_pose = parse_range_image_and_camera_projection(frame)
        if range_image_top_pose is None:
            return

        frame_pose = tf.convert_to_tensor(np.reshape(np.array(frame.pose.transform), [4, 4]))
        range_image_top_pose_tensor = tf.reshape(
            tf.convert_to_tensor(range_image_top_pose.data),
            range_image_top_pose.shape.dims,
        )
        range_image_top_pose_tensor_rotation = transform_utils.get_rotation_matrix(
            range_image_top_pose_tensor[..., 0],
            range_image_top_pose_tensor[..., 1],
            range_image_top_pose_tensor[..., 2],
        )
        range_image_top_pose_tensor_translation = range_image_top_pose_tensor[..., 3:]
        range_image_top_pose_tensor = transform_utils.get_transform(
            range_image_top_pose_tensor_rotation,
            range_image_top_pose_tensor_translation,
        )

        calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
        all_pts = []
        for calibration in calibrations:
            if calibration.name not in range_images:
                continue
            range_image = range_images[calibration.name][0]

            if len(calibration.beam_inclinations) == 0:
                beam_inclinations = range_image_utils.compute_inclination(
                    tf.constant(
                        [
                            calibration.beam_inclination_min,
                            calibration.beam_inclination_max,
                        ]
                    ),
                    height=range_image.shape.dims[0],
                )
            else:
                beam_inclinations = tf.constant(calibration.beam_inclinations)
            beam_inclinations = tf.reverse(beam_inclinations, axis=[-1])

            extrinsic = np.reshape(np.array(calibration.extrinsic.transform), [4, 4])
            range_image_tensor = tf.reshape(
                tf.convert_to_tensor(range_image.data), range_image.shape.dims
            )
            mask_index = tf.where(range_image_tensor[..., 0] > 0)

            pixel_pose_local = None
            frame_pose_local = None
            if calibration.name == dataset_pb2.LaserName.TOP:
                pixel_pose_local = tf.expand_dims(range_image_top_pose_tensor, axis=0)
                frame_pose_local = tf.expand_dims(frame_pose, axis=0)

            _, points_cart = extract_point_cloud_from_range_image(
                tf.expand_dims(range_image_tensor[..., 0], axis=0),
                tf.expand_dims(extrinsic, axis=0),
                tf.expand_dims(tf.convert_to_tensor(beam_inclinations), axis=0),
                pixel_pose=pixel_pose_local,
                frame_pose=frame_pose_local,
            )
            points_cart = tf.squeeze(points_cart, axis=0)
            all_pts.append(tf.gather_nd(points_cart, mask_index).numpy())

        if not all_pts:
            return
        pts = np.concatenate(all_pts, axis=0)
        ego2world = np.array(frame.pose.transform).reshape(4, 4)
        pts = (ego2world[:3, :3] @ pts.T + ego2world[:3, 3:4]).T
        pts.astype(np.float32).tofile(
            f"{self.save_dir}/{file_name}/lidar/{str(frame_idx).zfill(3)}.bin"
        )

    def save_dynamic_mask(self, frame, file_name, frame_idx, class_valid="all"):
        raise NotImplementedError("save_dynamic_mask is installed by _init_worker")


def _configure_runtime(tf_threads):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if tf_threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(tf_threads))
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(tf_threads))
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")


def _make_parallel_dynamic_mask():
    """Build a dynamic mask saver that does not depend on saved image files."""

    def save_dynamic_mask(self, frame, file_name, frame_idx, class_valid="all"):
        assert class_valid in ["all", "human", "vehicle"], "Invalid class valid"
        if class_valid == "all":
            valid_classes = WAYMO_DYNAMIC_CLASSES
        elif class_valid == "human":
            valid_classes = WAYMO_HUMAN_CLASSES
        else:
            valid_classes = WAYMO_VEHICLE_CLASSES

        mask_dir = f"{self.save_dir}/{file_name}/dynamic_mask"
        os.makedirs(mask_dir, exist_ok=True)

        filter_available = any(
            label.num_top_lidar_points_in_box > 0 for label in frame.laser_labels
        )
        for img in frame.images:
            image = Image.open(BytesIO(img.image))
            width, height = image.size
            dynamic_mask = np.zeros((height, width), dtype=np.float32)
            calibration = next(
                cc for cc in frame.context.camera_calibrations if cc.name == img.name
            )

            for label in frame.laser_labels:
                class_name = WAYMO_CLASSES[label.type]
                if class_name not in valid_classes:
                    continue

                box = label.box
                meta = label.metadata
                speed = np.linalg.norm([meta.speed_x, meta.speed_y])
                if not box.ByteSize():
                    continue
                if (filter_available and not label.num_top_lidar_points_in_box) or (
                    not filter_available and not label.num_lidar_points_in_box
                ):
                    continue

                box_coords = np.array(
                    [
                        [
                            box.center_x,
                            box.center_y,
                            box.center_z,
                            box.length,
                            box.width,
                            box.height,
                            box.heading,
                        ]
                    ]
                )
                corners = box_utils.get_upright_3d_box_corners(box_coords)[0].numpy()
                projected_corners = project_vehicle_to_image(
                    frame.pose, calibration, corners
                )
                u, v, ok = projected_corners.transpose()
                ok = ok.astype(bool)
                if not all(ok):
                    continue

                u = np.clip(u[ok], 0, calibration.width)
                v = np.clip(v[ok], 0, calibration.height)
                if u.max() - u.min() == 0 or v.max() - v.min() == 0:
                    continue

                x0 = int(u.min())
                y0 = int(v.min())
                x1 = int(u.max())
                y1 = int(v.max())
                dynamic_mask[y0:y1, x0:x1] = np.maximum(
                    dynamic_mask[y0:y1, x0:x1],
                    speed,
                )

            dynamic_mask = np.clip((dynamic_mask > 1.0) * 255, 0, 255).astype(np.uint8)
            dynamic_mask = Image.fromarray(dynamic_mask, "L")
            dynamic_mask_path = os.path.join(
                mask_dir,
                f"{self.cam_list[img.name - 1]}/{str(frame_idx).zfill(3)}.png",
            )
            dynamic_mask.save(dynamic_mask_path)

    return save_dynamic_mask


def _make_parallel_calib():
    def save_calib(self, frame, file_name, frame_idx):
        ego2world = np.array(frame.pose.transform).reshape(4, 4)
        for camera in frame.context.camera_calibrations:
            cam2ego = np.array(camera.extrinsic.transform).reshape(4, 4) @ OPENCV2DATASET
            cam2world = ego2world @ cam2ego
            np.savetxt(
                join(
                    self.save_dir,
                    f"{file_name}/cam2world/{self.cam_list[camera.name - 1]}/{str(frame_idx).zfill(3)}.txt",
                ),
                cam2world,
            )

    return save_calib


def _normalize_colors(colors):
    colors = np.asarray(colors)
    if colors.ndim != 2 or colors.shape[1] < 3:
        raise ValueError(f"Expected colors with shape (N, 3+), got {colors.shape}")

    colors = colors[:, :3].astype(np.float64)
    if colors.max(initial=0.0) > 1.0:
        colors /= 255.0
    return np.clip(colors, 0.0, 1.0)


def _write_points3d_ply_fallback(output_path, points, colors):
    colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    vertex = np.empty(
        len(points),
        dtype=[
            ("x", "<f8"),
            ("y", "<f8"),
            ("z", "<f8"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"] = points[:, 0]
    vertex["y"] = points[:, 1]
    vertex["z"] = points[:, 2]
    vertex["red"] = colors_u8[:, 0]
    vertex["green"] = colors_u8[:, 1]
    vertex["blue"] = colors_u8[:, 2]

    with open(output_path, "wb") as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {len(vertex)}\n".encode("ascii"))
        f.write(b"property double x\n")
        f.write(b"property double y\n")
        f.write(b"property double z\n")
        f.write(b"property uchar red\n")
        f.write(b"property uchar green\n")
        f.write(b"property uchar blue\n")
        f.write(b"end_header\n")
        vertex.tofile(f)


def _convert_npz_to_points3d_ply(npz_path, output_path, write_ascii=False):
    data = np.load(npz_path)
    if "world_points_tps" in data:
        points = np.asarray(data["world_points_tps"], dtype=np.float64)
    elif "points" in data:
        points = np.asarray(data["points"], dtype=np.float64)
    else:
        raise KeyError(
            "Input NPZ must contain 'world_points_tps' or 'points'. "
            f"Found keys: {list(data.files)}"
        )
    if "colors" not in data:
        raise KeyError(f"Input NPZ must contain 'colors'. Found keys: {list(data.files)}")

    colors = np.asarray(data["colors"])
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points with shape (N, 3), got {points.shape}")
    if len(colors) != len(points):
        raise ValueError(
            f"Point/color count mismatch: {len(points)} points, {len(colors)} colors"
        )

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors = _normalize_colors(colors[valid])

    try:
        import open3d as o3d
    except ImportError:
        _write_points3d_ply_fallback(output_path, points, colors)
        return len(points)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    ok = o3d.io.write_point_cloud(
        str(output_path),
        pcd,
        write_ascii=write_ascii,
        compressed=False,
    )
    if not ok:
        raise RuntimeError(f"Open3D failed to write PLY: {output_path}")
    return len(points)


def _savez_talo_compatible(output_path, **arrays):
    """Write npz files byte-compatible with TALO's ZIP64 np.savez output."""

    with zipfile.ZipFile(
        output_path,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
    ) as zf:
        for key, value in arrays.items():
            info = zipfile.ZipInfo(f"{key}.npy")
            info.compress_type = zipfile.ZIP_STORED
            info.file_size = 1 << 32
            with zf.open(info, mode="w", force_zip64=True) as fid:
                np.save(fid, value, allow_pickle=True)

    with zipfile.ZipFile(output_path, mode="r") as zf:
        header_offsets = [info.header_offset for info in zf.infolist()]

    with open(output_path, "r+b") as f:
        for header_offset in header_offsets:
            f.seek(header_offset + 18)
            f.write(b"\xff" * 8)


def _remap_linear_rgb_opencv_like(image, uv):
    """Sample RGB uint8 image close to cv2.remap(..., INTER_LINEAR)."""

    height, width = image.shape[:2]
    x = uv[:, 0].astype(np.float32)
    y = uv[:, 1].astype(np.float32)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)

    table_size = 32
    fx = np.rint((x - x0) * table_size).astype(np.int64)
    fy = np.rint((y - y0) * table_size).astype(np.int64)

    x_over = fx >= table_size
    y_over = fy >= table_size
    x0[x_over] += 1
    y0[y_over] += 1
    fx[x_over] = 0
    fy[y_over] = 0

    x1 = x0 + 1
    y1 = y0 + 1
    w00 = (table_size - fx) * (table_size - fy)
    w01 = fx * (table_size - fy)
    w10 = (table_size - fx) * fy
    w11 = fx * fy

    out = np.zeros((len(uv), 3), dtype=np.int32)

    def add_weighted(xs, ys, weights):
        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height) & (weights > 0)
        if np.any(valid):
            out[valid] += image[ys[valid], xs[valid]].astype(np.int32) * weights[
                valid, None
            ]

    add_weighted(x0, y0, w00)
    add_weighted(x1, y0, w01)
    add_weighted(x0, y1, w10)
    add_weighted(x1, y1, w11)
    return np.clip((out + 512) >> 10, 0, 255).astype(np.uint8)


def _sample_rgb_remap(image, uv):
    try:
        import cv2
    except ImportError:
        return _remap_linear_rgb_opencv_like(image, uv)

    return cv2.remap(
        image,
        uv[:, 0],
        uv[:, 1],
        interpolation=cv2.INTER_LINEAR,
    ).reshape(-1, 3)


def _save_scene_gt_points_and_ply(target_dir, scene_name):
    """Keep GT_points.npz as source data, then export points3d.ply from it."""

    import numpy as np

    scene_dir = join(target_dir, scene_name)
    gt_points_path = join(scene_dir, "GT_points.npz")
    points3d_path = join(scene_dir, "points3d.ply")
    if os.path.exists(gt_points_path):
        return _convert_npz_to_points3d_ply(gt_points_path, points3d_path)

    lidar_paths = sorted(glob(join(scene_dir, "lidar", "*.bin")))
    if not lidar_paths:
        return 0

    cam_list = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]
    intrinsic_by_cam = {}
    for cam in cam_list:
        intrinsic_path = join(scene_dir, "intrinsic", f"{cam}.txt")
        if os.path.exists(intrinsic_path):
            intrinsic_by_cam[cam] = np.loadtxt(intrinsic_path)

    if not intrinsic_by_cam:
        return 0

    all_points = []
    all_colors = []
    for lidar_path in lidar_paths:
        frame_name = os.path.splitext(os.path.basename(lidar_path))[0]
        xyz_world = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 3)
        if len(xyz_world) == 0:
            continue

        point_rgb_sum = np.zeros((len(xyz_world), 3), dtype=np.float32)
        point_count = np.zeros(len(xyz_world), dtype=np.uint16)

        for cam, intrinsic in intrinsic_by_cam.items():
            image_path = join(scene_dir, "image", cam, f"{frame_name}.jpg")
            cam2world_path = join(scene_dir, "cam2world", cam, f"{frame_name}.txt")
            if not os.path.exists(image_path) or not os.path.exists(cam2world_path):
                continue

            image = np.asarray(Image.open(image_path).convert("RGB"))
            height, width = image.shape[:2]
            cam2world = np.loadtxt(cam2world_path)
            world2cam = np.linalg.inv(cam2world)
            xyz_camera = (
                world2cam[:3, :3] @ xyz_world.T + world2cam[:3, 3:4]
            ).T
            xyz_image = (intrinsic @ xyz_camera.T).T
            depth = xyz_image[:, 2]
            uv_image = np.divide(
                xyz_image[:, :2],
                xyz_image[:, 2:3],
                out=np.full_like(xyz_image[:, :2], np.nan),
                where=xyz_image[:, 2:3] != 0,
            )
            valid_mask = (
                (depth > 0)
                & np.isfinite(uv_image).all(axis=1)
                & (uv_image[:, 0] >= 0)
                & (uv_image[:, 0] < width)
                & (uv_image[:, 1] >= 0)
                & (uv_image[:, 1] < height)
            )
            if not np.any(valid_mask):
                continue

            uv_valid = uv_image[valid_mask].astype(np.float32)
            point_count[valid_mask] += 1
            point_rgb_sum[valid_mask] += _sample_rgb_remap(image, uv_valid)

        colored_mask = point_count > 0
        if not np.any(colored_mask):
            continue

        all_points.append(xyz_world[colored_mask])
        all_colors.append(point_rgb_sum[colored_mask] / point_count[colored_mask, None])

    if not all_points:
        return 0

    points = np.concatenate(all_points, axis=0).astype(np.float32, copy=False)
    colors = np.concatenate(all_colors, axis=0) / 255.0
    _savez_talo_compatible(
        gt_points_path,
        points=points,
        colors=colors,
    )
    return _convert_npz_to_points3d_ply(gt_points_path, points3d_path)


def _save_scene_sky_masks(target_dir, scene_name, source_dir):
    if not source_dir:
        return 0

    source_sky_dir = join(source_dir, scene_name, "sky_masks")
    if not os.path.isdir(source_sky_dir):
        return 0

    target_sky_dir = join(target_dir, scene_name, "sky_masks")
    if os.path.abspath(source_sky_dir) == os.path.abspath(target_sky_dir):
        return len(glob(join(target_sky_dir, "*", "*.png")))

    shutil.rmtree(target_sky_dir, ignore_errors=True)
    shutil.copytree(source_sky_dir, target_sky_dir, copy_function=shutil.copy2)
    return len(glob(join(target_sky_dir, "*", "*.png")))


def _init_worker(data_root, target_dir, process_keys, tf_threads):
    global _WORKER_DATASET_PB2
    global _WORKER_PROCESSOR

    _configure_runtime(tf_threads)

    if tf_threads > 0:
        try:
            tf.config.threading.set_intra_op_parallelism_threads(tf_threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass

    WaymoProcessor.save_calib = _make_parallel_calib()
    WaymoProcessor.save_dynamic_mask = _make_parallel_dynamic_mask()

    _WORKER_DATASET_PB2 = dataset_pb2
    _WORKER_PROCESSOR = WaymoProcessor(
        load_dir=data_root,
        save_dir=target_dir,
        process_keys=process_keys,
        workers=1,
    )


def _run_output_task(task):
    scene_name, frame_idx, raw_frame_idx, output_key, frame_bytes = task

    frame = _WORKER_DATASET_PB2.Frame()
    frame.ParseFromString(frame_bytes)

    processor = _WORKER_PROCESSOR
    if (
        processor.selected_waymo_locations is not None
        and frame.context.stats.location not in processor.selected_waymo_locations
    ):
        return output_key, raw_frame_idx, frame_idx, False

    if output_key == "images":
        processor.save_image(frame, scene_name, frame_idx)
    elif output_key == "calib":
        processor.save_calib(frame, scene_name, frame_idx)
    elif output_key == "lidar":
        processor.save_lidar(frame, scene_name, frame_idx)
    elif output_key == "dynamic_masks":
        processor.save_dynamic_mask(frame, scene_name, frame_idx, class_valid="all")
    else:
        raise ValueError(f"Unknown process key: {output_key}")

    return output_key, raw_frame_idx, frame_idx, True


def _scene_name_from_tfrecord(path):
    name = os.path.basename(path)
    return f"{name.split('-')[1].split('_')[0]}"


def _create_scene_folders(target_dir, scene_name, process_keys):
    cam_list = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]
    shutil.rmtree(join(target_dir, scene_name), ignore_errors=True)
    if "images" in process_keys:
        for cam in cam_list:
            os.makedirs(join(target_dir, scene_name, "image", cam), exist_ok=True)
    if "calib" in process_keys:
        for cam in cam_list:
            os.makedirs(join(target_dir, scene_name, "cam2world", cam), exist_ok=True)
        os.makedirs(join(target_dir, scene_name, "intrinsic"), exist_ok=True)
    if "lidar" in process_keys:
        os.makedirs(join(target_dir, scene_name, "lidar"), exist_ok=True)
    if "dynamic_masks" in process_keys:
        for cam in cam_list:
            os.makedirs(join(target_dir, scene_name, "dynamic_mask", cam), exist_ok=True)


def _save_scene_intrinsics_once(tfrecord_path, target_dir, scene_name):
    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type="")
    first_record = next(iter(dataset), None)
    if first_record is None:
        return

    frame = dataset_pb2.Frame()
    frame.ParseFromString(first_record.numpy())

    cam_list = ["FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"]
    for camera in frame.context.camera_calibrations:
        fx, fy, cx, cy = list(camera.intrinsic)[:4]
        intrinsic = np.array(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            dtype=np.float64,
        )
        np.savetxt(
            join(target_dir, scene_name, "intrinsic", f"{cam_list[camera.name - 1]}.txt"),
            intrinsic,
        )


def _iter_scene_tasks(tfrecord_path, scene_name, process_keys):
    import tensorflow as tf

    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type="")
    frame_idx = 0
    for raw_frame_idx, data in enumerate(dataset):
        # Keep every raw frame when exporting the full-resolution point cloud.
        # if raw_frame_idx % 5 != 0:
        #     continue
        frame_bytes = data.numpy()
        for output_key in process_keys:
            yield scene_name, frame_idx, raw_frame_idx, output_key, frame_bytes
        frame_idx += 1


def _count_raw_frames(tfrecord_path):
    import tensorflow as tf

    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type="")
    return sum(1 for _ in dataset)


def _convert_scene(args, tfrecord_path, scene_ordinal, total_scenes):
    scene_name = _scene_name_from_tfrecord(tfrecord_path)
    _create_scene_folders(args.target_dir, scene_name, args.process_keys)
    if "calib" in args.process_keys:
        _save_scene_intrinsics_once(tfrecord_path, args.target_dir, scene_name)

    num_raw_frames = _count_raw_frames(tfrecord_path)
    selected_frames = (num_raw_frames + 4) // 5
    total_tasks = selected_frames * len(args.process_keys)
    workers = min(args.workers, total_tasks)

    print(
        f"[scene {scene_ordinal}/{total_scenes}] {scene_name}: "
        f"{selected_frames} sampled frames, {total_tasks} output tasks, "
        f"{workers} worker(s)",
        flush=True,
    )

    started_at = time.perf_counter()
    if workers == 1:
        _init_worker(args.data_root, args.target_dir, args.process_keys, args.tf_threads)
        iterator = map(_run_output_task, _iter_scene_tasks(tfrecord_path, scene_name, args.process_keys))
        for _ in tqdm(iterator, total=total_tasks, desc=f"File {scene_name}", dynamic_ncols=True):
            pass
    else:
        ctx = mp.get_context(args.mp_start_method)
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(args.data_root, args.target_dir, args.process_keys, args.tf_threads),
        ) as pool:
            iterator = pool.imap_unordered(
                _run_output_task,
                _iter_scene_tasks(tfrecord_path, scene_name, args.process_keys),
                chunksize=1,
            )
            for _ in tqdm(iterator, total=total_tasks, desc=f"File {scene_name}", dynamic_ncols=True):
                pass

    if {"images", "lidar", "calib"}.issubset(args.process_keys):
        point_count = _save_scene_gt_points_and_ply(args.target_dir, scene_name)
        if point_count:
            print(
                f"[scene {scene_ordinal}/{total_scenes}] saved "
                f"GT_points.npz and points3d.ply with {point_count} points",
                flush=True,
            )
        else:
            print(
                f"[scene {scene_ordinal}/{total_scenes}] skipped GT point cloud export "
                "because no colorized lidar points were available",
                flush=True,
            )

    sky_mask_count = _save_scene_sky_masks(
        args.target_dir,
        scene_name,
        args.sky_masks_source_dir,
    )
    if sky_mask_count:
        print(
            f"[scene {scene_ordinal}/{total_scenes}] saved sky_masks "
            f"with {sky_mask_count} mask(s)",
            flush=True,
        )

    elapsed = time.perf_counter() - started_at
    print(f"[scene {scene_ordinal}/{total_scenes}] done {scene_name} in {elapsed:.2f}s")
    return scene_name, selected_frames, total_tasks, elapsed


def _parse_scene_indices(raw_indices, num_scenes):
    if raw_indices is None:
        return list(range(num_scenes))

    bad = [idx for idx in raw_indices if idx < 0 or idx >= num_scenes]
    if bad:
        raise ValueError(f"Scene indices out of range 0..{num_scenes - 1}: {bad}")
    return raw_indices


def parse_args():
    ap = argparse.ArgumentParser(
        "Waymo to TALO custom format using per-frame output-task multiprocessing"
    )
    ap.add_argument(
        "--data_root",
        default="/home/vuongho/workplace/dataset/waymo_open_dataset_v_1_4_3",
        help="Waymo data root containing .tfrecord files",
    )
    ap.add_argument("--target_dir", default="Data/waymo", help="Output root")
    ap.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 12)),
        help="Maximum output tasks to run in parallel per scene",
    )
    ap.add_argument(
        "--tf_threads",
        type=int,
        default=1,
        help="TensorFlow intra-op threads per process. Keep this low with many workers.",
    )
    ap.add_argument(
        "--scene_indices",
        type=int,
        nargs="+",
        default=None,
        help="Optional sorted tfrecord indices to process, e.g. --scene_indices 0 3 8",
    )
    ap.add_argument(
        "--process_keys",
        nargs="+",
        default=["images", "lidar", "calib", "dynamic_masks"],
        choices=["images", "lidar", "calib", "dynamic_masks"],
        help="Outputs to generate. Default matches extract_waymo.py.",
    )
    ap.add_argument(
        "--mp_start_method",
        default="spawn",
        choices=("fork", "spawn", "forkserver"),
        help="Multiprocessing start method. spawn is safer with TensorFlow.",
    )
    ap.add_argument(
        "--convert_npz_to_ply",
        default=None,
        help=(
            "Convert an existing GT_points.npz or tps_fitted_points.npz to PLY "
            "and exit."
        ),
    )
    ap.add_argument(
        "--ply_output",
        default=None,
        help="Output path for --convert_npz_to_ply. Default: input path with .ply suffix.",
    )
    ap.add_argument(
        "--ply_ascii",
        action="store_true",
        help="Write ASCII PLY for --convert_npz_to_ply instead of binary.",
    )
    ap.add_argument(
        "--sky_masks_source_dir",
        default="/home/vuongho/workplace/TALO/Data/waymo",
        help=(
            "Optional source root containing per-scene sky_masks to copy into "
            "the extracted output. Use an empty string to skip."
        ),
    )
    return ap.parse_args()


def main():
    args = parse_args()
    if args.convert_npz_to_ply:
        if args.ply_output:
            output_path = args.ply_output
        elif os.path.basename(args.convert_npz_to_ply) == "GT_points.npz":
            output_path = join(os.path.dirname(args.convert_npz_to_ply), "points3d.ply")
        else:
            output_path = os.path.splitext(args.convert_npz_to_ply)[0] + ".ply"
        point_count = _convert_npz_to_points3d_ply(
            args.convert_npz_to_ply,
            output_path,
            write_ascii=args.ply_ascii,
        )
        print(f"Wrote: {output_path}")
        print(f"Points: {point_count}")
        print(f"Format: {'ascii' if args.ply_ascii else 'binary_little_endian'} PLY")
        return

    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.tf_threads < 0:
        raise ValueError("--tf_threads must be >= 0")

    tfrecord_paths = sorted(glob(join(args.data_root, "*.tfrecord")))
    if not tfrecord_paths:
        raise RuntimeError(f"No .tfrecord files found in {args.data_root}")

    scene_indices = _parse_scene_indices(args.scene_indices, len(tfrecord_paths))
    print(f"Found {len(tfrecord_paths)} tfrecord scene(s).")
    print(f"Processing {len(scene_indices)} scene(s).")
    print(f"Process keys: {args.process_keys}")
    print(f"Per-scene workers: {args.workers}")

    started_at = time.perf_counter()
    results = []
    for scene_ordinal, scene_index in enumerate(scene_indices, start=1):
        results.append(
            _convert_scene(
                args,
                tfrecord_paths[scene_index],
                scene_ordinal,
                len(scene_indices),
            )
        )

    total_seconds = time.perf_counter() - started_at
    total_frames = sum(item[1] for item in results)
    total_tasks = sum(item[2] for item in results)
    print("Finished conversion.")
    print(f"Sampled frames: {total_frames}")
    print(f"Output tasks: {total_tasks}")
    print(f"Wall time: {total_seconds:.2f}s")
    if total_seconds > 0:
        print(f"Sampled frames/sec: {total_frames / total_seconds:.2f}")
        print(f"Output tasks/sec: {total_tasks / total_seconds:.2f}")


if __name__ == "__main__":
    main()
# python process_data/extract_waymo_multi-cpus_TALO.py \
#     --data_root /home/vuongho/workplace/dataset/waymo_open_dataset_v_1_4_3 \
#     --target_dir data/waymo \
#     --workers 96 \
#     --tf_threads 1
