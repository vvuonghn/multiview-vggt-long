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
from io import BytesIO
from glob import glob
from os.path import join

from tqdm import tqdm


_WORKER_PROCESSOR = None
_WORKER_DATASET_PB2 = None


def _configure_runtime(tf_threads):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if tf_threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(tf_threads))
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(tf_threads))
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")


def _install_waymo_parse_patch(extract_waymo_module):
    """Patch Waymo devkit bytearray parsing for newer protobuf runtimes."""

    tf = extract_waymo_module.tf
    dataset_pb2 = extract_waymo_module.dataset_pb2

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

    extract_waymo_module.parse_range_image_and_camera_projection = (
        parse_range_image_and_camera_projection
    )


def _make_parallel_dynamic_mask(extract_waymo_module):
    """Build a dynamic mask saver that does not depend on saved image files."""

    np = extract_waymo_module.np
    os_module = extract_waymo_module.os
    Image = extract_waymo_module.Image
    box_utils = extract_waymo_module.box_utils
    project_vehicle_to_image = extract_waymo_module.project_vehicle_to_image
    WAYMO_CLASSES = extract_waymo_module.WAYMO_CLASSES
    WAYMO_DYNAMIC_CLASSES = extract_waymo_module.WAYMO_DYNAMIC_CLASSES
    WAYMO_HUMAN_CLASSES = extract_waymo_module.WAYMO_HUMAN_CLASSES
    WAYMO_VEHICLE_CLASSES = extract_waymo_module.WAYMO_VEHICLE_CLASSES

    def save_dynamic_mask(self, frame, file_name, frame_idx, class_valid="all"):
        assert class_valid in ["all", "human", "vehicle"], "Invalid class valid"
        if class_valid == "all":
            valid_classes = WAYMO_DYNAMIC_CLASSES
        elif class_valid == "human":
            valid_classes = WAYMO_HUMAN_CLASSES
        else:
            valid_classes = WAYMO_VEHICLE_CLASSES

        mask_dir = f"{self.save_dir}/{file_name}/dynamic_mask"
        os_module.makedirs(mask_dir, exist_ok=True)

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
            dynamic_mask_path = os_module.path.join(
                mask_dir,
                f"{self.cam_list[img.name - 1]}/{str(frame_idx).zfill(3)}.png",
            )
            dynamic_mask.save(dynamic_mask_path)

    return save_dynamic_mask


def _make_parallel_calib(extract_waymo_module):
    np = extract_waymo_module.np
    join_func = extract_waymo_module.join
    OPENCV2DATASET = extract_waymo_module.OPENCV2DATASET

    def save_calib(self, frame, file_name, frame_idx):
        ego2world = np.array(frame.pose.transform).reshape(4, 4)
        for camera in frame.context.camera_calibrations:
            cam2ego = np.array(camera.extrinsic.transform).reshape(4, 4) @ OPENCV2DATASET
            cam2world = ego2world @ cam2ego
            np.savetxt(
                join_func(
                    self.save_dir,
                    f"{file_name}/cam2world/{self.cam_list[camera.name - 1]}/{str(frame_idx).zfill(3)}.txt",
                ),
                cam2world,
            )

    return save_calib


def _init_worker(data_root, target_dir, process_keys, tf_threads):
    global _WORKER_DATASET_PB2
    global _WORKER_PROCESSOR

    _configure_runtime(tf_threads)

    import tensorflow as tf

    import extract_waymo
    from extract_waymo import WaymoProcessor

    if tf_threads > 0:
        try:
            tf.config.threading.set_intra_op_parallelism_threads(tf_threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass

    _install_waymo_parse_patch(extract_waymo)
    WaymoProcessor.save_calib = _make_parallel_calib(extract_waymo)
    WaymoProcessor.save_dynamic_mask = _make_parallel_dynamic_mask(extract_waymo)

    _WORKER_DATASET_PB2 = extract_waymo.dataset_pb2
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
    import numpy as np
    import tensorflow as tf

    import extract_waymo

    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type="")
    first_record = next(iter(dataset), None)
    if first_record is None:
        return

    frame = extract_waymo.dataset_pb2.Frame()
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
        if raw_frame_idx % 5 != 0:
            continue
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
    return ap.parse_args()


def main():
    args = parse_args()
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
# python dataset/extract_waymo_multi_cpus.py     --data_root /home/vuongho/workplace/dataset/waymo_open_dataset_v_1_4_3     --target_dir Data/waymo_cpus     --workers 96     --tf_threads 1