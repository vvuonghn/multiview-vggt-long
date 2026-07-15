import numpy as np
import argparse

import os
import glob
import shutil
import threading
import time
import warnings
import torch
from tqdm.auto import tqdm
import cv2
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import gc
import sys
import json
import hashlib
import re


current_dir = os.path.dirname(os.path.abspath(__file__))
base_models_path = os.path.join(current_dir, 'base_models')
if base_models_path not in sys.path:
    sys.path.append(base_models_path)

try:
    import onnxruntime
except ImportError:
    print("onnxruntime not found. Sky segmentation may not work.")

warnings.filterwarnings("ignore", message=r"xFormers is available.*", category=UserWarning)

from LoopModels.LoopModel import LoopDetector
from LoopModelDBoW.retrieval.retrieval_dbow import RetrievalDBOW

from base_models.base_model import VGGTAdapter,Pi3Adapter,MapAnythingAdapter
from loop_utils.visual_util import segment_sky, download_file_from_url

import numpy as np

from loop_utils.sim3loop import Sim3LoopOptimizer
from loop_utils.sim3utils import *
from rig_aware.optimizer import optimize_rig_aware_from_runner
from datetime import datetime

from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

from loop_utils.config_utils import load_config
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
DEFAULT_CAMERA_ORDER = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
COMPACT_JSON_LIST_KEYS = (
    "chunk_indices",
    "chunk_indices_image",
    "loop_list",
    "loop_image_score",
    "loop_results",
    "shape",
)


class ParallelVGGTAdapter(VGGTAdapter):
    def infer_chunks(self, image_path_chunks):
        """
        Run several independent chunks in one VGGT forward pass.

        image_path_chunks is a list of chunks, where each chunk is a list of image
        paths. The resulting tensor shape is [B, S, 3, H, W]. VGGT treats B as
        independent sequences; chunks are not mixed through the sequence axis.
        """
        from base_models.vggt.utils.load_fn import load_and_preprocess_images
        from base_models.vggt.utils.pose_enc import pose_encoding_to_extri_intri

        if len(image_path_chunks) == 0:
            return []

        sequence_lengths = {len(paths) for paths in image_path_chunks}
        if len(sequence_lengths) != 1:
            raise ValueError(
                "Batched VGGT chunks must have the same number of images. "
                f"Got lengths: {sorted(sequence_lengths)}"
            )

        load_start = time.perf_counter()
        chunk_tensors = [
            load_and_preprocess_images(
                image_paths,
                pad_to_largest_canvas=self.config['Model'].get('pad_to_largest_canvas', False),
                canvas_size=self.config['Model'].get('image_resolution'),
            )
            for image_paths in image_path_chunks
        ]
        images = torch.stack(chunk_tensors, dim=0).to(self.device)
        self._sync_if_cuda()
        print(f"Loaded {len(image_path_chunks)} chunks x {images.shape[1]} images")
        print(f"[Batch] VGGT input shape: {tuple(images.shape)}")
        print(f"[Timing] load batched images: {time.perf_counter() - load_start:.3f}s")

        assert len(images.shape) == 5
        assert images.shape[2] == 3

        torch.cuda.empty_cache()
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                self._sync_if_cuda()
                recon_start = time.perf_counter()
                predictions = self.model(images)
                self._sync_if_cuda()
                print(f"[Timing] batched 3d reconstruction: {time.perf_counter() - recon_start:.3f}s")
        torch.cuda.empty_cache()

        pose_start = time.perf_counter()
        print("Converting batched pose encoding to extrinsic and intrinsic matrices...")
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
        ones = torch.tensor([0, 0, 0, 1], dtype=extrinsic.dtype, device=extrinsic.device)
        ones = ones.view(1, 1, 1, 4).repeat(extrinsic.shape[0], extrinsic.shape[1], 1, 1)
        extrinsic_homo = torch.cat([extrinsic, ones], dim=2)
        predictions["extrinsic"] = torch.inverse(extrinsic_homo)
        predictions["intrinsic"] = intrinsic
        self._sync_if_cuda()
        print(f"[Timing] batched pose conversion: {time.perf_counter() - pose_start:.3f}s")

        returned = {
            'world_points': predictions["world_points"],
            'world_points_conf': predictions["world_points_conf"],
            'extrinsic': predictions["extrinsic"],
            'intrinsic': predictions["intrinsic"],
            'depth': predictions["depth"],
            'depth_conf': predictions["depth_conf"],
            'images': predictions["images"],
            'mask': None,
        }

        cpu_start = time.perf_counter()
        chunk_predictions = []
        for batch_idx in range(images.shape[0]):
            single = {}
            for key, value in returned.items():
                if isinstance(value, torch.Tensor):
                    single[key] = value[batch_idx].detach().cpu().numpy()
                else:
                    single[key] = value
            chunk_predictions.append(single)
        print(f"[Timing] batched tensor split to cpu/numpy: {time.perf_counter() - cpu_start:.3f}s")
        return chunk_predictions


def _camera_key(camera_name):
    return camera_name.lower()


def _image_files_in_dir(image_dir):
    image_paths = []
    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(glob.glob(os.path.join(image_dir, f"*{ext}")))
    return sorted(image_paths)


def _parse_camera_order(camera_order):
    if camera_order is None:
        return list(DEFAULT_CAMERA_ORDER)
    if isinstance(camera_order, str):
        return [cam.strip() for cam in camera_order.split(",") if cam.strip()]
    return list(camera_order)


def _find_camera_dir(image_dir, camera_name):
    exact_path = os.path.join(image_dir, camera_name)
    if os.path.isdir(exact_path):
        return camera_name, exact_path

    target_key = _camera_key(camera_name)
    for entry in sorted(os.listdir(image_dir)):
        entry_path = os.path.join(image_dir, entry)
        if os.path.isdir(entry_path) and _camera_key(entry) == target_key:
            return entry, entry_path

    return None, None


def _preprocess_boolean_mask(mask, final_hw, target_size=518):
    """Apply VGGT crop-mode geometry to a boolean mask."""
    height, width = mask.shape[:2]
    new_width = target_size
    new_height = round(height * (new_width / width) / 14) * 14
    mask = cv2.resize(mask.astype(np.uint8), (new_width, new_height), interpolation=cv2.INTER_NEAREST).astype(bool)

    if new_height > target_size:
        start_y = (new_height - target_size) // 2
        mask = mask[start_y:start_y + target_size, :]

    final_h, final_w = final_hw
    pad_h = final_h - mask.shape[0]
    pad_w = final_w - mask.shape[1]
    if pad_h < 0 or pad_w < 0:
        return cv2.resize(mask.astype(np.uint8), (final_w, final_h), interpolation=cv2.INTER_NEAREST).astype(bool)

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return np.pad(mask, ((pad_top, pad_bottom), (pad_left, pad_right)), constant_values=False)


def _get_largest_canvas_size(image_paths):
    sizes = []
    for image_path in image_paths:
        with Image.open(image_path) as img:
            sizes.append(img.size)
    max_width = max(width for width, _ in sizes)
    max_height = max(height for _, height in sizes)
    return max_width, max_height


def _preprocess_pad_to_largest_valid_masks(image_paths, final_hw, canvas_size=None, target_size=518):
    """Pad images to the largest original canvas, then return non-padding masks after VGGT preprocess."""
    if canvas_size is None:
        canvas_size = _get_largest_canvas_size(image_paths)
    canvas_width, canvas_height = canvas_size
    valid_masks = []
    for image_path in image_paths:
        with Image.open(image_path) as img:
            width, height = img.size
        pad_left = (canvas_width - width) // 2
        pad_top = (canvas_height - height) // 2
        valid = np.zeros((canvas_height, canvas_width), dtype=bool)
        valid[pad_top:pad_top + height, pad_left:pad_left + width] = True
        valid_masks.append(_preprocess_boolean_mask(valid, final_hw, target_size=target_size))
    return np.stack(valid_masks, axis=0)


def _default_sky_mask_path(image_path):
    path = Path(image_path)
    scene_dir = path.parents[2]
    camera_name = path.parent.name
    return scene_dir / "sky_masks" / camera_name / f"{path.stem}.png"


def _find_sky_mask_path(image_path):
    path = Path(image_path)
    try:
        scene_dir = path.parents[2]
        camera_name = path.parent.name
    except IndexError:
        return None

    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        mask_path = scene_dir / "sky_masks" / camera_name / f"{path.stem}{ext}"
        if mask_path.exists():
            return mask_path
    return None


def _load_or_create_sky_mask(image_path, onnx_session):
    mask_path = _find_sky_mask_path(image_path)
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            return mask

    if onnx_session is None:
        return None

    mask_path = _default_sky_mask_path(image_path)
    os.makedirs(mask_path.parent, exist_ok=True)
    return segment_sky(image_path, onnx_session, str(mask_path))


def _preprocess_sky_mask_on_largest_canvas(image_path, canvas_size, final_hw, onnx_session=None, target_size=518):
    """Return True for non-sky pixels after pad-to-largest-canvas and VGGT preprocess."""
    mask = _load_or_create_sky_mask(image_path, onnx_session)
    if mask is None:
        return np.ones(final_hw, dtype=bool)

    canvas_width, canvas_height = canvas_size
    height, width = mask.shape[:2]
    pad_left = (canvas_width - width) // 2
    pad_top = (canvas_height - height) // 2
    canvas = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    canvas[pad_top:pad_top + height, pad_left:pad_left + width] = mask
    return _preprocess_boolean_mask(canvas > 0, final_hw, target_size=target_size)


def _compute_loose_alignment_conf_threshold(conf1, conf2, config):
    pointcloud_cfg = config.get("Model", {}).get("Pointcloud_Save", {})
    scale = float(pointcloud_cfg.get("align_conf_threshold_scale", 0.1))
    return min(np.median(conf1), np.median(conf2)) * scale


def _compute_strict_alignment_conf_threshold(conf1, conf2, config):
    pointcloud_cfg = config.get("Model", {}).get("Pointcloud_Save", {})
    percentile = pointcloud_cfg.get("align_conf_threshold_percentile")
    if percentile is None:
        return _compute_loose_alignment_conf_threshold(conf1, conf2, config)
    percentile = float(percentile)
    if percentile <= 1.0:
        percentile *= 100.0

    valid1 = conf1[np.isfinite(conf1) & (conf1 > 0)]
    valid2 = conf2[np.isfinite(conf2) & (conf2 > 0)]
    if len(valid1) == 0 or len(valid2) == 0:
        return -1.0
    return min(np.percentile(valid1, percentile), np.percentile(valid2, percentile))


def remove_duplicates(data_list):
    """
        data_list: [(67, (3386, 3406), 48, (2435, 2455)), ...]
    """
    seen = {} 
    result = []
    
    for item in data_list:
        if item[0] == item[2]:
            continue

        key = (item[0], item[2])
        
        if key not in seen.keys():
            seen[key] = True
            result.append(item)
    
    return result


def extract_p2_k_matrix(calib_path):
    """from calib.txt get K  (kitti)"""

    calib_path = Path(calib_path)
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")

    with open(calib_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('P2:'):
                values = line.split(':')[1].split()
                values = [float(v) for v in values]
                p2_matrix = np.array(values).reshape(3, 4)
                k_matrix = p2_matrix[:3, :3]
                return k_matrix, p2_matrix

    raise ValueError("P2 not found in calibration file")

class LongSeqResult:
    def __init__(self):
        self.combined_extrinsics = []
        self.combined_intrinsics = []
        self.combined_depth_maps = []
        self.combined_depth_confs = []
        self.combined_world_points = []
        self.combined_world_points_confs = []
        self.all_camera_poses = []
        self.all_camera_intrinsics = [] 

class VGGT_Long:
    def __init__(self, image_dir, save_dir, config, camera_order=None, loop_camera="FRONT", traj_camera="FRONT", use_sky_mask=True):
        self.config = config

        self.chunk_size = self.config['Model']['chunk_size']
        self.overlap = self.config['Model']['overlap']
        self.chunk_alignment = self.overlap
        self.chunk_batch_size = max(
            1,
            int(self.config['Model'].get(
                'chunk_batch_size',
                self.config['Model'].get('n_workers', 1),
            )),
        )
        self.seed = 42
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.use_sky_mask = use_sky_mask
        self.skyseg_session = None
        self.useDBoW = self.config['Model']['useDBoW']

        self.img_dir = image_dir
        self.img_list = None
        self.img_meta = []
        self.is_multiview = False
        self.active_camera_order = []
        configured_camera_order = (
            camera_order
            if camera_order is not None
            else self.config.get("Model", {}).get("camera_order")
        )
        self.camera_order = _parse_camera_order(configured_camera_order)
        self.loop_camera = loop_camera
        self.traj_camera = traj_camera
        self.loop_index_to_global = []
        self.loop_detection_dir = None
        offline_config = self.config.get('Offline', {})
        build_features_config = offline_config.get('build_features', {})
        optimize_config = offline_config.get('optimize', {})

        self.run_root_dir = save_dir
        self.build_features_dir = os.path.join(save_dir, build_features_config.get('root_dir', 'build_features'))
        self.optimize_dir = os.path.join(save_dir, optimize_config.get('output_dir', 'optimize'))
        self.output_dir = self.optimize_dir

        self.loop_feature_dir = os.path.join(
            save_dir,
            build_features_config.get('loop_feature_dir', 'build_features/loop_features'),
        )
        self.vggt_cache_dir = os.path.join(
            save_dir,
            build_features_config.get('vggt_dir', 'build_features/vggt'),
        )
        self.result_unaligned_dir = os.path.join(self.vggt_cache_dir, 'chunks')
        self.loop_chunk_cache_dir = os.path.join(self.vggt_cache_dir, 'loop_chunks')
        self.pcd_unaligned_dir = os.path.join(self.vggt_cache_dir, 'pcd_unaligned')
        self.result_aligned_dir = os.path.join(
            save_dir,
            optimize_config.get('aligned_chunk_dir', 'optimize/aligned_chunks'),
        )
        self.result_loop_dir = os.path.join(
            save_dir,
            optimize_config.get('loop_chunk_dir', 'optimize/loop_chunks'),
        )
        self.pcd_dir = os.path.join(
            save_dir,
            optimize_config.get('pcd_dir', 'optimize/pcd'),
        )
        
        self.all_camera_poses = []
        self.all_camera_intrinsics = [] 
        self.save_unaligned_pcd = bool(build_features_config.get('save_unaligned_pcd', True))
        
        self.delete_temp_files = self.config['Model']['delete_temp_files']

        if self.config['Weights']['model'] == 'VGGT':
            self.model = ParallelVGGTAdapter(self.config)
        elif self.config['Weights']['model'] == 'Pi3':
            self.model = Pi3Adapter(self.config)
        elif self.config['Weights']['model'] == 'Mapanything':
            self.model = MapAnythingAdapter(self.config)
        else:
            raise ValueError(f"Unsupported model: {self.config['Weights']['model']}. ")

        self.chunk_indices = None # [(begin_idx, end_idx), ...]

        self.loop_list = [] # e.g. [(1584, 139), ...]
        self.loop_image_score = []
        self.loop_results = []
        self.loop_chunk_files = []
        self.cache_file_records = {
            "loop_features": {},
            "vggt_chunks": {},
            "vggt_loop_chunks": {},
        }

        self.loop_optimizer = Sim3LoopOptimizer(self.config)

        self.sim3_list = [] # [(s [1,], R [3,3], T [3,]), ...]

        self.loop_sim3_list = [] # [(chunk_idx_a, chunk_idx_b, s [1,], R [3,3], T [3,]), ...]

        self.loop_predict_list = []

        self.loop_enable = self.config['Model']['loop_enable']
        self.loop_chunk_size = int(self.config['Model'].get('loop_chunk_size', 20))

        if self.loop_enable:
            if self.useDBoW:
                self.retrieval = RetrievalDBOW(config=self.config)
            else:
                loop_info_save_path = os.path.join(save_dir, "loop_closures.txt")
                self.loop_detector = LoopDetector(
                    image_dir=image_dir,
                    output=loop_info_save_path,
                    config=self.config
                )

        print(f'init done. chunk_batch_size={self.chunk_batch_size}')

    def apply_multiview_chunk_settings(self):
        model_config = self.config.get("Model", {})
        num_cameras = len(self.active_camera_order)
        chunk_timesteps = model_config.get("chunk_timesteps")
        overlap_timesteps = model_config.get("overlap_timesteps")
        chunk_alignment_timesteps = model_config.get("chunk_alignment_timesteps")
        loop_chunk_timesteps = model_config.get("loop_chunk_timesteps")

        if chunk_timesteps is not None:
            self.chunk_size = int(chunk_timesteps) * num_cameras
        if overlap_timesteps is not None:
            self.overlap = int(overlap_timesteps) * num_cameras
        if chunk_alignment_timesteps is not None:
            self.chunk_alignment = int(chunk_alignment_timesteps) * num_cameras
        else:
            self.chunk_alignment = int(model_config.get("chunk_alignment", self.overlap))
        if loop_chunk_timesteps is not None:
            self.loop_chunk_size = int(loop_chunk_timesteps) * num_cameras
        else:
            self.loop_chunk_size = int(model_config.get("loop_chunk_size", self.loop_chunk_size))

        if self.overlap % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] overlap={self.overlap} is not divisible by "
                f"{num_cameras} cameras; chunk overlap may split a timestep."
            )
        if self.loop_chunk_size % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] loop_chunk_size={self.loop_chunk_size} is not divisible by "
                f"{num_cameras} cameras; loop chunk may split a timestep."
            )
        if self.chunk_alignment % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] chunk_alignment={self.chunk_alignment} is not divisible by "
                f"{num_cameras} cameras; alignment may split a timestep."
            )
        if self.chunk_size % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] chunk_size={self.chunk_size} is not divisible by "
                f"{num_cameras} cameras; chunks may split a timestep."
            )
        if self.chunk_alignment > self.overlap:
            raise ValueError(
                f"[SETTING ERROR] chunk_alignment ({self.chunk_alignment}) must be less than or "
                f"equal to overlap ({self.overlap})"
            )

        print(
            f"Multiview chunk settings: chunk_size={self.chunk_size} images "
            f"({self.chunk_size / num_cameras:g} timestamps), overlap={self.overlap} images "
            f"({self.overlap / num_cameras:g} timestamps), chunk_alignment={self.chunk_alignment} images "
            f"({self.chunk_alignment / num_cameras:g} timestamps)"
        )

    def load_image_list(self):
        flat_images = _image_files_in_dir(self.img_dir)
        if flat_images:
            raise ValueError(
                "[MULTIVIEW ERROR] vggt-long-multiview.py expects a parent image_dir "
                "containing one subdirectory per camera, not a flat image folder."
            )

        camera_to_images = {}
        requested_to_actual = {}
        for camera_name in self.camera_order:
            actual_name, camera_dir = _find_camera_dir(self.img_dir, camera_name)
            if camera_dir is None:
                continue

            image_paths = _image_files_in_dir(camera_dir)
            if image_paths:
                camera_to_images[actual_name] = {Path(path).stem: path for path in image_paths}
                requested_to_actual[camera_name] = actual_name

        if not camera_to_images:
            raise ValueError(f"[DIR EMPTY] No images found in {self.img_dir}!")

        missing_cameras = [cam for cam in self.camera_order if cam not in requested_to_actual]
        if missing_cameras:
            raise ValueError(f"[MULTIVIEW ERROR] Missing camera folders under {self.img_dir}: {missing_cameras}")

        self.active_camera_order = [requested_to_actual[cam] for cam in self.camera_order]
        expected_num_cameras = self.config.get("Model", {}).get("n_camera")
        if expected_num_cameras is not None and len(self.active_camera_order) != int(expected_num_cameras):
            raise ValueError(
                f"[MULTIVIEW ERROR] Expected {int(expected_num_cameras)} cameras from "
                f"Model.n_camera, got {len(self.active_camera_order)}: {self.active_camera_order}"
            )
        common_stems = None
        for paths_by_stem in camera_to_images.values():
            stems = set(paths_by_stem.keys())
            common_stems = stems if common_stems is None else common_stems & stems

        common_stems = sorted(common_stems or [])
        if not common_stems:
            raise ValueError(f"[MULTIVIEW ERROR] No common timestamps across cameras under {self.img_dir}")

        self.img_list = []
        self.img_meta = []
        for time_idx, stem in enumerate(common_stems):
            for camera_name in self.active_camera_order:
                self.img_list.append(camera_to_images[camera_name][stem])
                self.img_meta.append({"time_idx": time_idx, "camera": camera_name, "stem": stem})

        self.is_multiview = True
        total_discovered = sum(len(paths) for paths in camera_to_images.values())
        used_count = len(self.img_list)
        skipped_count = total_discovered - used_count
        print(
            f"Found {used_count} multiview images from {len(self.active_camera_order)} cameras "
            f"and {len(common_stems)} timestamps"
        )
        print(f"Camera order: {self.active_camera_order}")
        if skipped_count > 0:
            print(f"Skipped {skipped_count} images without a complete timestamp across selected cameras")
        self.apply_multiview_chunk_settings()

    def save_multiview_frame_manifest(self):
        if not self.is_multiview or self.chunk_indices is None:
            return

        manifest_path = os.path.join(self.vggt_cache_dir, "multiview_frame_manifest.csv")
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w") as f:
            f.write("pcd_file,chunk_idx,time_idx,stem,image_names_ordered\n")
            num_cameras = len(self.active_camera_order)
            for chunk_idx, (start_idx, end_idx) in enumerate(self.chunk_indices):
                pcd_file = f"{chunk_idx}_pcd.ply"
                for group_start in range(start_idx, end_idx, num_cameras):
                    group_end = min(group_start + num_cameras, end_idx)
                    group_meta = self.img_meta[group_start:group_end]
                    group_paths = self.img_list[group_start:group_end]
                    if not group_meta:
                        continue

                    time_idx = group_meta[0]["time_idx"]
                    stem = group_meta[0]["stem"]
                    image_names = [
                        f"{meta['camera']}/{Path(path).name}"
                        for path, meta in zip(group_paths, group_meta)
                    ]
                    f.write(
                        f"{pcd_file},{chunk_idx},{time_idx},{stem},{'|'.join(image_names)}\n"
                    )
        print(f"Multiview frame manifest saved to {manifest_path}")

    def save_chunk_manifest(self):
        if not self.is_multiview or self.chunk_indices is None:
            return

        manifest_path = os.path.join(self.vggt_cache_dir, "chunk_manifest.txt")
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w") as f:
            f.write(f"camera_order: {','.join(self.active_camera_order)}\n")
            f.write(f"chunk_size_images: {self.chunk_size}\n")
            f.write(f"overlap_images: {self.overlap}\n")
            f.write(f"chunk_alignment_images: {self.chunk_alignment}\n")
            f.write(f"num_cameras: {len(self.active_camera_order)}\n\n")
            f.write(f"chunk_size_timesteps: {self.chunk_size // len(self.active_camera_order)}\n")
            f.write(f"overlap_timesteps: {self.overlap // len(self.active_camera_order)}\n")
            f.write(f"chunk_alignment_timesteps: {self.chunk_alignment // len(self.active_camera_order)}\n\n")
            f.write(f"loop_chunk_size_images: {self.loop_chunk_size}\n")
            f.write(f"loop_chunk_timesteps: {self.loop_chunk_size // len(self.active_camera_order)}\n\n")
            for chunk_idx, (start_idx, end_idx) in enumerate(self.chunk_indices):
                timestep_start, timestep_end = self._image_range_to_timestep_range((start_idx, end_idx))
                f.write(f"chunk {chunk_idx}: timestep_idx=[{timestep_start},{timestep_end})\n")
                self._write_manifest_image_range(f, (start_idx, end_idx), indent="  ")
                f.write("\n")

            loop_results = list(getattr(self, "loop_results", []))
            if loop_results:
                f.write("loop_chunks:\n")
                for loop_idx, item in enumerate(loop_results):
                    chunk_idx_a, range_a, chunk_idx_b, range_b = item
                    filename = self._loop_chunk_filename(loop_idx, item)
                    timestep_a = self._image_range_to_timestep_range(range_a)
                    timestep_b = self._image_range_to_timestep_range(range_b)
                    f.write(
                        f"loop {loop_idx}: file=vggt/loop_chunks/{filename} "
                        f"chunk_a={chunk_idx_a} timestep_a=[{timestep_a[0]},{timestep_a[1]}) "
                        f"chunk_b={chunk_idx_b} timestep_b=[{timestep_b[0]},{timestep_b[1]})\n"
                    )
                    f.write("  range_a:\n")
                    self._write_manifest_image_range(f, range_a, indent="    ")
                    f.write("  range_b:\n")
                    self._write_manifest_image_range(f, range_b, indent="    ")
                f.write("\n")
        print(f"Chunk manifest saved to {manifest_path}")

    def _write_manifest_image_range(self, file_obj, image_range, indent="  "):
        num_cameras = len(self.active_camera_order)
        start_idx, end_idx = image_range
        for group_start in range(start_idx, end_idx, num_cameras):
            group_meta = self.img_meta[group_start:group_start + num_cameras]
            group_paths = self.img_list[group_start:group_start + num_cameras]
            if not group_meta:
                continue
            image_names = [
                f"{meta['camera']}/{Path(path).name}"
                for path, meta in zip(group_paths, group_meta)
            ]
            file_obj.write(indent + ", ".join(image_names) + "\n")

    def _image_range_to_timestep_range(self, image_range):
        if not self.is_multiview:
            return image_range
        num_cameras = len(self.active_camera_order)
        start_idx, end_idx = image_range
        return start_idx // num_cameras, (end_idx + num_cameras - 1) // num_cameras

    def _timestep_range_to_image_range(self, timestep_range):
        if not self.is_multiview:
            return tuple(timestep_range)
        num_cameras = len(self.active_camera_order)
        start_idx, end_idx = timestep_range
        return start_idx * num_cameras, end_idx * num_cameras

    def _get_loop_camera_paths(self):
        if not self.is_multiview:
            return self.img_list, list(range(len(self.img_list)))

        loop_camera = self._resolve_active_camera(self.loop_camera)
        if loop_camera is None:
            fallback = self._resolve_active_camera("FRONT") or self.active_camera_order[0]
            print(
                f"[MULTIVIEW WARNING] loop camera '{self.loop_camera}' was not found; "
                f"using '{fallback}' instead."
            )
            loop_camera = fallback
            self.loop_camera = fallback

        loop_paths = []
        loop_index_to_global = []
        for global_idx, (path, meta) in enumerate(zip(self.img_list, self.img_meta)):
            if meta["camera"] == loop_camera:
                loop_paths.append(path)
                loop_index_to_global.append(global_idx)

        if not loop_paths:
            raise ValueError(f"[MULTIVIEW ERROR] No images found for loop camera '{loop_camera}'")

        self.loop_index_to_global = loop_index_to_global
        return loop_paths, loop_index_to_global

    def _resolve_active_camera(self, camera_name):
        target_key = _camera_key(camera_name)
        for active_camera in self.active_camera_order:
            if _camera_key(active_camera) == target_key:
                return active_camera
        return None

    def _prepare_loop_detection_dir(self, loop_paths):
        loop_dir = os.path.join(self.build_features_dir, "_tmp_loop_images")
        os.makedirs(loop_dir, exist_ok=True)

        for filename in os.listdir(loop_dir):
            file_path = os.path.join(loop_dir, filename)
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.remove(file_path)

        for loop_idx, src_path in enumerate(loop_paths):
            suffix = Path(src_path).suffix or ".jpg"
            dst_path = os.path.join(loop_dir, f"{loop_idx:06d}{suffix}")
            try:
                os.symlink(os.path.abspath(src_path), dst_path)
            except OSError:
                shutil.copy2(src_path, dst_path)

        self.loop_detection_dir = loop_dir
        return loop_dir

    def _build_overlap_alignment_inputs(self, chunk_data1, chunk_data2):
        if self.is_multiview:
            num_cameras = len(self.active_camera_order)
            if self.chunk_size % num_cameras != 0:
                raise ValueError(
                    f"[MULTIVIEW ERROR] chunk_size={self.chunk_size} must be divisible by "
                    f"num_cameras={num_cameras}"
                )
            if self.overlap % num_cameras != 0:
                raise ValueError(
                    f"[MULTIVIEW ERROR] overlap={self.overlap} must be divisible by "
                    f"num_cameras={num_cameras}"
                )
            if self.chunk_alignment % num_cameras != 0:
                raise ValueError(
                    f"[MULTIVIEW ERROR] chunk_alignment={self.chunk_alignment} must be divisible by "
                    f"num_cameras={num_cameras}"
                )
            print(
                f"  flattened multiview overlap: {self.overlap // num_cameras} timestamps x "
                f"{num_cameras} cameras = {self.overlap} frame point maps"
            )
            print(
                f"  using alignment window: {self.chunk_alignment // num_cameras} timestamps x "
                f"{num_cameras} cameras = {self.chunk_alignment} frame point maps"
            )

        alignment_count = self.chunk_alignment
        chunk2_alignment_start = self.overlap - alignment_count
        chunk2_alignment_end = self.overlap
        point_map1 = chunk_data1['world_points'][-alignment_count:]
        point_map2 = chunk_data2['world_points'][chunk2_alignment_start:chunk2_alignment_end]
        conf1 = chunk_data1['world_points_conf'][-alignment_count:]
        conf2 = chunk_data2['world_points_conf'][chunk2_alignment_start:chunk2_alignment_end]

        mask = None
        if chunk_data1["mask"] is not None:
            mask1 = chunk_data1["mask"][-alignment_count:]
            mask2 = chunk_data2["mask"][chunk2_alignment_start:chunk2_alignment_end]
            mask = mask1.squeeze() & mask2.squeeze()

        return point_map1, point_map2, conf1, conf2, mask

    def _unproject_depth_to_world_points(self, depth_maps, extrinsics_c2w, intrinsics):
        depth_maps = np.asarray(depth_maps)
        if depth_maps.ndim == 4 and depth_maps.shape[-1] == 1:
            depth_maps = depth_maps[..., 0]
        if depth_maps.ndim != 3:
            raise ValueError(f"Expected depth maps with shape (N, H, W), got {depth_maps.shape}")

        extrinsics_c2w = np.asarray(extrinsics_c2w)
        intrinsics = np.asarray(intrinsics)
        if extrinsics_c2w.ndim != 3 or extrinsics_c2w.shape[-2:] != (4, 4):
            raise ValueError(f"Expected C2W extrinsics with shape (N, 4, 4), got {extrinsics_c2w.shape}")
        if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
            raise ValueError(f"Expected intrinsics with shape (N, 3, 3), got {intrinsics.shape}")
        if len(depth_maps) != len(extrinsics_c2w) or len(depth_maps) != len(intrinsics):
            raise ValueError("Depth maps, extrinsics, and intrinsics must have the same frame count")

        n_frames, height, width = depth_maps.shape
        ys, xs = np.meshgrid(
            np.arange(height, dtype=np.float32),
            np.arange(width, dtype=np.float32),
            indexing="ij",
        )
        world_points = np.empty((n_frames, height, width, 3), dtype=np.float32)
        depth_constraint_config = self.config.get("Model", {}).get("sim3_constraint", {}).get("deep", {})
        min_depth = float(depth_constraint_config.get("min_depth", 1e-6))

        for frame_idx in range(n_frames):
            depth = depth_maps[frame_idx].astype(np.float32, copy=False)
            intrinsic = intrinsics[frame_idx]
            fx = float(intrinsic[0, 0])
            fy = float(intrinsic[1, 1])
            cx = float(intrinsic[0, 2])
            cy = float(intrinsic[1, 2])
            cam_points = np.stack(
                [
                    (xs - cx) * depth / fx,
                    (ys - cy) * depth / fy,
                    depth,
                ],
                axis=-1,
            )
            c2w = extrinsics_c2w[frame_idx]
            world_points[frame_idx] = cam_points @ c2w[:3, :3].T + c2w[:3, 3]
            invalid = (~np.isfinite(depth)) | (depth <= min_depth)
            world_points[frame_idx][invalid] = np.nan

        return world_points

    def _build_depth_constraints(self, chunk_data, begin, end):
        sim3_constraint, constraint_weights = get_sim3_constraint_config(self.config)
        depth_constraint_config = sim3_constraint.get("deep", {})
        if constraint_weights["deep"] <= 0.0:
            return None, None
        required_keys = ("depth", "extrinsic", "intrinsic")
        if any(key not in chunk_data or chunk_data[key] is None for key in required_keys):
            return None, None

        depth = np.asarray(chunk_data["depth"])[begin:end]
        depth_points = self._unproject_depth_to_world_points(
            depth,
            np.asarray(chunk_data["extrinsic"])[begin:end],
            np.asarray(chunk_data["intrinsic"])[begin:end],
        )

        depth_conf = chunk_data.get("depth_conf")
        if depth_conf is None:
            depth_conf = np.ones(depth_points.shape[:-1], dtype=np.float32)
        else:
            depth_conf = np.asarray(depth_conf)[begin:end]
            if depth_conf.ndim == 4 and depth_conf.shape[-1] == 1:
                depth_conf = depth_conf[..., 0]

        depth_maps = depth
        if depth_maps.ndim == 4 and depth_maps.shape[-1] == 1:
            depth_maps = depth_maps[..., 0]
        valid_depth = np.isfinite(depth_maps) & (
            depth_maps > float(depth_constraint_config.get("min_depth", 1e-6))
        )
        depth_conf = depth_conf.astype(np.float32, copy=False) * valid_depth.astype(np.float32)
        return depth_points, depth_conf

    def _build_overlap_depth_constraints(self, chunk_data1, chunk_data2):
        alignment_count = self.chunk_alignment
        chunk2_alignment_start = self.overlap - alignment_count
        chunk2_alignment_end = self.overlap
        depth_points1, depth_conf1 = self._build_depth_constraints(
            chunk_data1,
            len(chunk_data1["world_points"]) - alignment_count,
            len(chunk_data1["world_points"]),
        )
        depth_points2, depth_conf2 = self._build_depth_constraints(
            chunk_data2,
            chunk2_alignment_start,
            chunk2_alignment_end,
        )
        return depth_points1, depth_conf1, depth_points2, depth_conf2

    def _build_range_depth_constraints(self, chunk_data, local_begin, local_end, loop_data, loop_begin, loop_end):
        depth_points_chunk, depth_conf_chunk = self._build_depth_constraints(
            chunk_data,
            local_begin,
            local_end,
        )
        depth_points_loop, depth_conf_loop = self._build_depth_constraints(
            loop_data,
            loop_begin,
            loop_end,
        )
        return depth_points_chunk, depth_conf_chunk, depth_points_loop, depth_conf_loop

    def _camera_centers_from_extrinsics(self, extrinsics):
        if extrinsics is None:
            return None
        extrinsics = np.asarray(extrinsics)
        if extrinsics.ndim != 3 or extrinsics.shape[-2:] != (4, 4):
            raise ValueError(f"Expected extrinsics with shape (N, 4, 4), got {extrinsics.shape}")
        return extrinsics[:, :3, 3]

    def _build_pose_anchor_constraints(self, extrinsics1, extrinsics2):
        extrinsics1 = np.asarray(extrinsics1)
        extrinsics2 = np.asarray(extrinsics2)
        centers1 = self._camera_centers_from_extrinsics(extrinsics1)
        centers2 = self._camera_centers_from_extrinsics(extrinsics2)
        if centers1 is None or centers2 is None:
            return None, None, None

        camera_pose_cfg = self.config.get("Model", {}).get("sim3_constraint", {}).get("camera_pose", {})
        use_rotation = bool(camera_pose_cfg.get("use_rotation_anchors", True))
        center_weight = float(camera_pose_cfg.get("translation_anchor_weight", 1.0))
        rotation_weight = float(camera_pose_cfg.get("rotation_anchor_weight", 0.35))
        if (not use_rotation) or rotation_weight <= 0.0:
            weights = np.full(len(centers1), max(center_weight, 1e-6), dtype=np.float32)
            return centers1, centers2, weights

        deltas = np.linalg.norm(np.diff(centers1, axis=0), axis=1)
        deltas = deltas[np.isfinite(deltas) & (deltas > 1e-6)]
        if len(deltas) == 0:
            deltas = np.linalg.norm(np.diff(centers2, axis=0), axis=1)
            deltas = deltas[np.isfinite(deltas) & (deltas > 1e-6)]
        if len(deltas) > 0:
            base_scale = float(np.median(deltas))
        else:
            spread = np.linalg.norm(np.nanmax(centers1, axis=0) - np.nanmin(centers1, axis=0))
            base_scale = float(spread) if np.isfinite(spread) and spread > 1e-6 else 1.0
        axis_length = max(
            float(camera_pose_cfg.get("rotation_anchor_scale", 0.35)) * base_scale,
            float(camera_pose_cfg.get("min_rotation_anchor_length", 0.05)),
        )

        rot1 = extrinsics1[:, :3, :3]
        rot2 = extrinsics2[:, :3, :3]
        anchor_sets1 = [centers1]
        anchor_sets2 = [centers2]
        weight_sets = [np.full(len(centers1), max(center_weight, 1e-6), dtype=np.float32)]
        for axis_idx in range(3):
            anchor_sets1.append(centers1 + axis_length * rot1[:, :, axis_idx])
            anchor_sets2.append(centers2 + axis_length * rot2[:, :, axis_idx])
            weight_sets.append(np.full(len(centers1), rotation_weight, dtype=np.float32))

        pose_points1 = np.concatenate(anchor_sets1, axis=0)
        pose_points2 = np.concatenate(anchor_sets2, axis=0)
        pose_weights = np.concatenate(weight_sets, axis=0)
        print(
            f"Built pose-anchor constraints: cameras={len(centers1)} "
            f"anchors={len(pose_points1)} axis_length={axis_length:.6g}"
        )
        return pose_points1, pose_points2, pose_weights

    def _camera_pose_mode(self):
        camera_pose_cfg = self.config.get("Model", {}).get("sim3_constraint", {}).get("camera_pose", {})
        return camera_pose_cfg.get("mode", "anchors")

    def _select_camera_pose_extrinsics(self, extrinsics):
        extrinsics = np.asarray(extrinsics)
        if not self.is_multiview:
            return extrinsics

        camera_pose_cfg = self.config.get("Model", {}).get("sim3_constraint", {}).get("camera_pose", {})
        selected_cameras = camera_pose_cfg.get("cameras")
        if selected_cameras is None and bool(camera_pose_cfg.get("use_all_cameras", False)):
            return extrinsics

        num_cameras = len(self.active_camera_order)
        if num_cameras == 0 or len(extrinsics) % num_cameras != 0:
            print(
                "[Align] cannot isolate configured cameras for camera-pose Sim(3); "
                "using all camera poses"
            )
            return extrinsics

        if selected_cameras is None:
            if self._camera_pose_mode() == "talo_joint":
                selected_cameras = [
                    camera_pose_cfg.get("reference_camera")
                    or self.config.get("Model", {}).get("rig_aware", {}).get("reference_camera")
                    or self.loop_camera
                    or self.active_camera_order[0]
                ]
            else:
                return extrinsics

        selected_cameras = _parse_camera_order(selected_cameras)
        selected_indices = []
        missing_cameras = []
        for selected_camera in selected_cameras:
            selected_key = _camera_key(selected_camera)
            camera_idx = None
            for idx, camera_name in enumerate(self.active_camera_order):
                if _camera_key(camera_name) == selected_key:
                    camera_idx = idx
                    break
            if camera_idx is None:
                missing_cameras.append(selected_camera)
            else:
                selected_indices.append(camera_idx)

        if missing_cameras:
            print(
                f"[Align] camera-pose Sim(3) cameras {missing_cameras} were not found in "
                f"{self.active_camera_order}; using all camera poses"
            )
            return extrinsics
        if not selected_indices:
            return extrinsics

        reshaped = extrinsics.reshape(-1, num_cameras, 4, 4)
        selected = reshaped[:, selected_indices].reshape(-1, 4, 4)
        selected_names = [self.active_camera_order[idx] for idx in selected_indices]
        print(
            f"[Align] camera-pose Sim(3) uses cameras {selected_names} "
            f"with {len(selected)} poses"
        )
        return selected

    def _build_overlap_pose_constraints(self, chunk_data1, chunk_data2):
        _, constraint_weights = get_sim3_constraint_config(self.config)
        if constraint_weights["camera_pose"] <= 0.0:
            return None, None, None
        if "extrinsic" not in chunk_data1 or "extrinsic" not in chunk_data2:
            return None, None, None

        alignment_count = self.chunk_alignment
        chunk2_alignment_start = self.overlap - alignment_count
        chunk2_alignment_end = self.overlap
        extrinsics1 = np.asarray(
            chunk_data1["extrinsic"][-alignment_count:]
        )
        extrinsics2 = np.asarray(
            chunk_data2["extrinsic"][chunk2_alignment_start:chunk2_alignment_end]
        )
        extrinsics1 = self._select_camera_pose_extrinsics(extrinsics1)
        extrinsics2 = self._select_camera_pose_extrinsics(extrinsics2)
        return self._build_pose_anchor_constraints(extrinsics1, extrinsics2)

    def _build_range_pose_constraints(self, chunk_data, local_begin, local_end, loop_data, loop_begin, loop_end):
        _, constraint_weights = get_sim3_constraint_config(self.config)
        if constraint_weights["camera_pose"] <= 0.0:
            return None, None, None
        if "extrinsic" not in chunk_data or "extrinsic" not in loop_data:
            return None, None, None

        extrinsics_chunk = np.asarray(
            chunk_data["extrinsic"][local_begin:local_end]
        )
        extrinsics_loop = np.asarray(
            loop_data["extrinsic"][loop_begin:loop_end]
        )
        extrinsics_chunk = self._select_camera_pose_extrinsics(extrinsics_chunk)
        extrinsics_loop = self._select_camera_pose_extrinsics(extrinsics_loop)
        return self._build_pose_anchor_constraints(extrinsics_chunk, extrinsics_loop)

    def get_loop_pairs(self):
        loop_image_paths, loop_index_to_global = self._get_loop_camera_paths()
        if self.is_multiview:
            print(
                f"Running loop detection on camera '{self.loop_camera}' "
                f"with {len(loop_image_paths)} images"
            )

        if self.useDBoW: # DBoW2
            for frame_id, img_path in tqdm(enumerate(loop_image_paths)):
                image_ori = np.array(Image.open(img_path))
                if len(image_ori.shape) == 2:
                    # gray to rgb
                    image_ori = cv2.cvtColor(image_ori, cv2.COLOR_GRAY2RGB)

                frame = image_ori # (height, width, 3)
                frame = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                self.retrieval(frame, frame_id)
                cands = self.retrieval.detect_loop(thresh=self.config['Loop']['DBoW']['thresh'], 
                                                   num_repeat=self.config['Loop']['DBoW']['num_repeat'])

                if cands is not None:
                    (i, j) = cands # e.g. cands = (812, 67)
                    self.retrieval.confirm_loop(i, j)
                    self.retrieval.found.clear()
                    self.loop_list.append((loop_index_to_global[i], loop_index_to_global[j]))

                self.retrieval.save_up_to(frame_id)

        else: # DNIO v2
            if self.is_multiview:
                loop_image_dir = self._prepare_loop_detection_dir(loop_image_paths)
                loop_info_save_path = os.path.join(self.output_dir, "loop_closures.txt")
                self.loop_detector = LoopDetector(
                    image_dir=loop_image_dir,
                    output=loop_info_save_path,
                    config=self.config
                )
            self.loop_detector.run()
            loop_list = self.loop_detector.get_loop_list()
            if self.is_multiview:
                self.loop_list = [
                    (loop_index_to_global[i], loop_index_to_global[j])
                    for i, j in loop_list
                ]
            else:
                self.loop_list = loop_list

    def process_single_chunk(self, range_1, chunk_idx=None, range_2=None, is_loop=False, loop_filename=None):
        chunk_label = (
            f"loop_{range_1[0]}_{range_1[1]}_{range_2[0]}_{range_2[1]}"
            if is_loop else f"chunk_{chunk_idx}"
        )
        chunk_timer = time.perf_counter()
        start_idx, end_idx = range_1
        chunk_image_paths = self.img_list[start_idx:end_idx]
        if range_2 is not None:
            start_idx, end_idx = range_2
            chunk_image_paths += self.img_list[start_idx:end_idx]

        prepare_start = time.perf_counter()
        model_image_paths = chunk_image_paths
        print(f"[Timing][{chunk_label}] prepare model inputs: {time.perf_counter() - prepare_start:.3f}s")

        predictions = self.model.infer_chunk(model_image_paths)
        cpu_start = time.perf_counter()
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                predictions[key] = predictions[key].cpu().numpy().squeeze(0)
        print(f"[Timing][{chunk_label}] tensor to cpu/numpy: {time.perf_counter() - cpu_start:.3f}s")
        
        # Save predictions to disk instead of keeping in memory
        if is_loop:
            save_dir = self.loop_chunk_cache_dir
            filename = loop_filename or f"loop_{range_1[0]}_{range_1[1]}_{range_2[0]}_{range_2[1]}.npy"
        else:
            if chunk_idx is None:
                raise ValueError("chunk_idx must be provided when is_loop is False")
            save_dir = self.result_unaligned_dir
            filename = f"chunk_{chunk_idx}.npy"
        
        save_path = os.path.join(save_dir, filename)
        os.makedirs(save_dir, exist_ok=True)
                    
        if not is_loop and range_2 is None:
            extrinsics = predictions['extrinsic']
            intrinsics = predictions['intrinsic']
            chunk_range = self.chunk_indices[chunk_idx]
            self.all_camera_poses.append((chunk_range, extrinsics))
            self.all_camera_intrinsics.append((chunk_range, intrinsics))

        predictions['depth'] = np.squeeze(predictions['depth'])
        mask_start = time.perf_counter()
        self._apply_non_sky_confidence_mask(predictions, chunk_image_paths)
        print(f"[Timing][{chunk_label}] apply mask: {time.perf_counter() - mask_start:.3f}s")

        save_start = time.perf_counter()
        np.save(save_path, predictions)
        if not is_loop and range_2 is None:
            self.record_cache_file(
                "vggt_chunks",
                f"chunk_{chunk_idx}",
                save_path,
                predictions["world_points"],
            )
        elif is_loop:
            self.record_cache_file(
                "vggt_loop_chunks",
                Path(filename).stem,
                save_path,
                predictions["world_points"],
            )
        print(f"[Timing][{chunk_label}] save npy: {time.perf_counter() - save_start:.3f}s")
        if self.save_unaligned_pcd and not is_loop and range_2 is None:
            pcd_start = time.perf_counter()
            self.save_chunk_pointcloud(predictions, chunk_idx, self.pcd_unaligned_dir)
            print(f"[Timing][{chunk_label}] save pointcloud: {time.perf_counter() - pcd_start:.3f}s")

        print(f"[Timing][{chunk_label}] total chunk: {time.perf_counter() - chunk_timer:.3f}s")
        
        return predictions if is_loop or range_2 is not None else None

    def process_chunk_batch(self, chunk_indices):
        if len(chunk_indices) == 0:
            return
        if (
            len(chunk_indices) == 1
            or not hasattr(self.model, "infer_chunks")
            or self.config['Model'].get('reference_frame_mid', False)
        ):
            for chunk_idx in chunk_indices:
                self.process_single_chunk(self.chunk_indices[chunk_idx], chunk_idx=chunk_idx)
            return

        batch_timer = time.perf_counter()
        chunk_labels = [f"chunk_{idx}" for idx in chunk_indices]
        chunk_ranges = [self.chunk_indices[idx] for idx in chunk_indices]
        chunk_image_paths = [self.img_list[start:end] for start, end in chunk_ranges]
        lengths = {len(paths) for paths in chunk_image_paths}

        if len(lengths) != 1:
            for chunk_idx in chunk_indices:
                self.process_single_chunk(self.chunk_indices[chunk_idx], chunk_idx=chunk_idx)
            return

        print(f"[Batch] Processing {chunk_labels}")
        predictions_list = self.model.infer_chunks(chunk_image_paths)
        if len(predictions_list) != len(chunk_indices):
            raise RuntimeError(
                f"Expected {len(chunk_indices)} batched predictions, got {len(predictions_list)}"
            )

        for chunk_idx, chunk_range, image_paths, predictions in zip(
            chunk_indices,
            chunk_ranges,
            chunk_image_paths,
            predictions_list,
        ):
            chunk_label = f"chunk_{chunk_idx}"
            cpu_start = time.perf_counter()
            predictions['depth'] = np.squeeze(predictions['depth'])
            print(f"[Timing][{chunk_label}] postprocess numpy: {time.perf_counter() - cpu_start:.3f}s")

            self.all_camera_poses.append((chunk_range, predictions['extrinsic']))
            self.all_camera_intrinsics.append((chunk_range, predictions['intrinsic']))

            mask_start = time.perf_counter()
            self._apply_non_sky_confidence_mask(predictions, image_paths)
            print(f"[Timing][{chunk_label}] apply mask: {time.perf_counter() - mask_start:.3f}s")

            save_start = time.perf_counter()
            save_path = os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, predictions)
            self.record_cache_file(
                "vggt_chunks",
                f"chunk_{chunk_idx}",
                save_path,
                predictions["world_points"],
            )
            print(f"[Timing][{chunk_label}] save npy: {time.perf_counter() - save_start:.3f}s")

            if self.save_unaligned_pcd:
                pcd_start = time.perf_counter()
                self.save_chunk_pointcloud(predictions, chunk_idx, self.pcd_unaligned_dir)
                print(f"[Timing][{chunk_label}] save pointcloud: {time.perf_counter() - pcd_start:.3f}s")

        print(f"[Timing][batch {chunk_indices[0]}-{chunk_indices[-1]}] total: {time.perf_counter() - batch_timer:.3f}s")

    def _apply_non_sky_confidence_mask(self, predictions, image_paths):
        conf = predictions.get("world_points_conf")
        if conf is None or len(image_paths) != conf.shape[0]:
            return

        final_hw = conf.shape[-2:]
        image_resolution = self.config.get("Model", {}).get("image_resolution")
        canvas_size = (
            tuple(int(v) for v in image_resolution)
            if image_resolution is not None
            else _get_largest_canvas_size(image_paths)
        )
        padding_mask = _preprocess_pad_to_largest_valid_masks(image_paths, final_hw, canvas_size=canvas_size)
        if self.use_sky_mask:
            missing_sky_masks = [
                image_path for image_path in image_paths
                if _find_sky_mask_path(image_path) is None
            ]
            if missing_sky_masks and self.skyseg_session is None:
                if "onnxruntime" not in globals():
                    raise ImportError("onnxruntime is required for sky masking. Install it or run with --disable_sky_mask.")
                if not os.path.exists("skyseg.onnx"):
                    print("Downloading skyseg.onnx...")
                    download_file_from_url(
                        "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx",
                        "skyseg.onnx",
                    )
                self.skyseg_session = onnxruntime.InferenceSession("skyseg.onnx")
            sky_masks = [
                _preprocess_sky_mask_on_largest_canvas(image_path, canvas_size, final_hw, self.skyseg_session)
                for image_path in image_paths
            ]
            valid_mask = padding_mask & np.stack(sky_masks, axis=0)
        else:
            valid_mask = padding_mask
        predictions["world_points_conf"] = conf * valid_mask.astype(conf.dtype)

        if predictions.get("mask") is None:
            predictions["mask"] = valid_mask
        else:
            predictions["mask"] = predictions["mask"].squeeze().astype(bool) & valid_mask

    def save_chunk_pointcloud(self, chunk_data, chunk_number, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        points = chunk_data['world_points'].reshape(-1, 3)
        colors = (chunk_data['images'].transpose(0, 2, 3, 1).reshape(-1, 3) * 255).astype(np.uint8)
        confs = chunk_data['world_points_conf'].reshape(-1)
        ply_path = os.path.join(output_dir, f'{chunk_number}_pcd.ply')
        pointcloud_config = self.config['Model']['Pointcloud_Save']
        use_conf_filter = pointcloud_config.get(
            'use_conf_filter',
            pointcloud_config.get('use_confidence_filtering', True),
        )
        valid_confs = confs[np.isfinite(confs) & (confs > 0)]
        if use_conf_filter and len(valid_confs) > 0:
            conf_percentile = float(pointcloud_config['conf_threshold_coef'])
            if conf_percentile <= 1.0:
                conf_percentile *= 100.0
            conf_threshold = np.percentile(valid_confs, conf_percentile)
        else:
            conf_threshold = -1.0
        save_confident_pointcloud_batch(
            points=points,
            colors=colors,
            confs=confs,
            output_path=ply_path,
            conf_threshold=conf_threshold,
            sample_ratio=pointcloud_config['sample_ratio']
        )

    def _preopt_metadata_path(self):
        return os.path.join(self.vggt_cache_dir, "chunk_metadata.json")

    def _legacy_preopt_metadata_path(self):
        return os.path.join(self.vggt_cache_dir, "preopt_cache_metadata.json")

    def _loop_chunk_filename(self, loop_idx, loop_result):
        chunk_idx_a, range_a, chunk_idx_b, range_b = loop_result
        return (
            f"loop_{loop_idx:06d}_"
            f"chunk_{chunk_idx_a}_{range_a[0]}_{range_a[1]}_"
            f"chunk_{chunk_idx_b}_{range_b[0]}_{range_b[1]}.npy"
        )

    def _loop_feature_cache_path(self):
        return os.path.join(self.build_features_dir, "loop_feature_cache.pt")

    def _loop_feature_root(self):
        return self.loop_feature_dir

    def _file_sha256(self, path, chunk_size=1024 * 1024):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def _cache_integrity_path(self):
        return self._preopt_metadata_path()

    def load_cache_integrity(self):
        if any(self.cache_file_records.get(group) for group in self.cache_file_records):
            return self.cache_file_records

        path = self._preopt_metadata_path()
        if os.path.exists(path):
            with open(path, "r") as f:
                metadata = json.load(f)
            self.cache_file_records = {
                "loop_features": metadata.get("loop_features", {}),
                "vggt_chunks": metadata.get("vggt_chunks", {}),
                "vggt_loop_chunks": metadata.get("vggt_loop_chunks", {}),
            }
            return self.cache_file_records

        return self.cache_file_records

    def save_cache_integrity(self, integrity):
        self.cache_file_records = integrity

    def record_cache_file(self, group, key, path, tensor_or_array=None):
        integrity = self.load_cache_integrity()
        integrity.setdefault(group, {})
        record = {
            "path": os.path.relpath(path, self.build_features_dir),
            "sha256": self._file_sha256(path),
        }
        if tensor_or_array is not None:
            record["shape"] = list(tensor_or_array.shape)
            record["dtype"] = str(tensor_or_array.dtype)
        integrity[group][key] = record
        self.save_cache_integrity(integrity)

    def verify_cache_file(self, group, key, path, tensor_or_array=None):
        integrity = self.load_cache_integrity()
        record = integrity.get(group, {}).get(key)
        if record is None:
            raise FileNotFoundError(
                f"Missing cache integrity record for {group}:{key}. "
                "Run --build_features again to regenerate cache metadata."
            )
        actual_hash = self._file_sha256(path)
        if actual_hash != record.get("sha256"):
            raise ValueError(
                f"Cache hash mismatch for {group}:{key}: {path}\n"
                f"expected {record.get('sha256')}\n"
                f"actual   {actual_hash}"
            )
        if tensor_or_array is not None:
            actual_shape = list(tensor_or_array.shape)
            actual_dtype = str(tensor_or_array.dtype)
            if actual_shape != record.get("shape"):
                raise ValueError(
                    f"Cache shape mismatch for {group}:{key}: expected {record.get('shape')}, got {actual_shape}"
                )
            if actual_dtype != record.get("dtype"):
                raise ValueError(
                    f"Cache dtype mismatch for {group}:{key}: expected {record.get('dtype')}, got {actual_dtype}"
                )

    def build_loop_feature_cache(self):
        if self.useDBoW:
            raise NotImplementedError("--build_features currently supports the DINO/SALAD loop detector, not DBoW.")

        loop_image_paths, loop_index_to_global = self._get_loop_camera_paths()
        if self.is_multiview:
            print(
                f"Detecting loops on camera '{self.loop_camera}' "
                f"with {len(loop_image_paths)} images"
            )
            loop_image_dir = self._prepare_loop_detection_dir(loop_image_paths)
        else:
            loop_image_dir = self.img_dir

        self.loop_detector = LoopDetector(
            image_dir=loop_image_dir,
            output=os.devnull,
            config=self.config
        )
        self.loop_detector.load_model()
        self.loop_detector.get_image_paths()
        descriptors = self.loop_detector.extract_descriptors()
        self.loop_detector.descriptors = descriptors.cpu()
        loop_closures = self.loop_detector.find_loop_closures()
        loop_list = self.loop_detector.get_loop_list()
        self.loop_list = [
            (loop_index_to_global[i], loop_index_to_global[j])
            for i, j in loop_list
        ]
        self.loop_image_score = [
            [
                os.path.relpath(loop_image_paths[i], self.img_dir),
                os.path.relpath(loop_image_paths[j], self.img_dir),
                float(score),
            ]
            for i, j, score in loop_closures
        ]
        self.loop_index_to_global = loop_index_to_global
        if self.loop_detection_dir and os.path.isdir(self.loop_detection_dir):
            shutil.rmtree(self.loop_detection_dir)
            self.loop_detection_dir = None
        print(f"Detected {len(self.loop_list)} loop pairs during build_features")

    def detect_loop_pairs_from_feature_cache(self):
        if self.useDBoW:
            raise NotImplementedError("--optimize from feature cache currently supports the DINO/SALAD loop detector, not DBoW.")

        loop_image_paths, loop_index_to_global = self._get_loop_camera_paths()
        camera_feature_dir = os.path.join(self._loop_feature_root(), self.loop_camera)
        if os.path.isdir(camera_feature_dir):
            feature_paths = []
            image_path_labels = []
            for image_path in loop_image_paths:
                stem = Path(image_path).stem
                feature_path = os.path.join(camera_feature_dir, f"{stem}.pt")
                if not os.path.exists(feature_path):
                    raise FileNotFoundError(
                        f"Missing loop feature for image stem '{stem}': {feature_path}. "
                        "Run --build_features with the same image set first."
                    )
                feature_paths.append(feature_path)
                image_path_labels.append(Path(stem))
            descriptors = []
            for image_path, feature_path in zip(loop_image_paths, feature_paths):
                descriptor = torch.load(feature_path, map_location="cpu")
                stem = Path(image_path).stem
                self.verify_cache_file(
                    "loop_features",
                    f"{self.loop_camera}/{stem}",
                    feature_path,
                    descriptor,
                )
                descriptors.append(descriptor)
            descriptor_tensor = torch.stack(descriptors, dim=0)
        else:
            cache_path = self._loop_feature_cache_path()
            if not os.path.exists(cache_path):
                raise FileNotFoundError(
                    f"Loop feature cache not found: {camera_feature_dir} or {cache_path}. "
                    "Run once with --build_features first."
                )
            cache = torch.load(cache_path, map_location="cpu")
            self.loop_camera = cache.get("loop_camera", self.loop_camera)
            descriptors_by_camera = cache["descriptors"]
            if not isinstance(descriptors_by_camera, dict):
                # Backward compatibility for older cache files.
                descriptors_by_camera = {self.loop_camera: descriptors_by_camera}

            if self.loop_camera not in descriptors_by_camera:
                raise KeyError(
                    f"Loop feature cache does not contain descriptors for camera '{self.loop_camera}'. "
                    f"Available cameras: {sorted(descriptors_by_camera.keys())}"
                )
            camera_cache = descriptors_by_camera[self.loop_camera]
            if isinstance(camera_cache, dict):
                descriptor_tensor = camera_cache["features"]
                loop_index_to_global = camera_cache["global_indices"]
            else:
                # Backward compatibility for older cache files.
                descriptor_tensor = camera_cache
                loop_index_to_global_by_camera = cache["loop_index_to_global"]
                if not isinstance(loop_index_to_global_by_camera, dict):
                    loop_index_to_global_by_camera = {self.loop_camera: loop_index_to_global_by_camera}
                if self.loop_camera not in loop_index_to_global_by_camera:
                    raise KeyError(
                        f"Loop feature cache does not contain index mapping for camera '{self.loop_camera}'. "
                        f"Available cameras: {sorted(loop_index_to_global_by_camera.keys())}"
                    )
                loop_index_to_global = loop_index_to_global_by_camera[self.loop_camera]
            image_path_labels = [
                Path(f"{self.loop_camera}_{idx:06d}")
                for idx in range(len(loop_index_to_global))
            ]

        loop_info_save_path = os.path.join(self.build_features_dir, "loop_closures.txt")
        os.makedirs(os.path.dirname(loop_info_save_path), exist_ok=True)
        self.loop_detector = LoopDetector(
            image_dir=self.output_dir,
            output=loop_info_save_path,
            config=self.config
        )
        self.loop_detector.descriptors = descriptor_tensor.cpu()
        self.loop_detector.image_paths = image_path_labels
        self.loop_detector.find_loop_closures()
        self.loop_detector.save_results()
        loop_list = self.loop_detector.get_loop_list()
        self.loop_list = [
            (loop_index_to_global[i], loop_index_to_global[j])
            for i, j in loop_list
        ]
        self.loop_index_to_global = loop_index_to_global
        print(f"Loaded {len(self.loop_list)} loop pairs from cached features")

    def save_cached_loop_pairs_to_output(self):
        loop_info_save_path = os.path.join(self.output_dir, "loop_closures.txt")
        os.makedirs(os.path.dirname(loop_info_save_path), exist_ok=True)
        with open(loop_info_save_path, "w") as f:
            f.write("# Cached Loop Detection Results (global_frame_i, global_frame_j)\n")
            f.write("\n# Loop pairs:\n")
            for i, j in self.loop_list:
                f.write(f"{i}, {j}\n")
        print(f"Cached loop pairs saved to {loop_info_save_path}")

    def _metadata_json_text(self, metadata):
        text = json.dumps(metadata, indent=2)
        for key in COMPACT_JSON_LIST_KEYS:
            value = metadata.get(key)
            if key == "shape":
                pattern = r'("shape": )\[\s+([0-9,\s]+?)\s+\]'
                text = re.sub(
                    pattern,
                    lambda match: match.group(1) + "[" + ", ".join(re.findall(r"\d+", match.group(2))) + "]",
                    text,
                )
                continue
            if isinstance(value, list):
                compact_value = json.dumps(value, separators=(", ", ": "))
                pattern = rf'("{re.escape(key)}": )\[[\s\S]*?\n  \]'
                text = re.sub(pattern, rf'\1{compact_value}', text, count=1)
        return text + "\n"

    def save_chunk_metadata(self):
        loop_results = list(getattr(self, "loop_results", []))
        if self.loop_enable:
            if not loop_results:
                loop_results = process_loop_list(
                    self.chunk_indices,
                    self.loop_list,
                    half_window=int(self.loop_chunk_size / 2),
                )
                loop_results = remove_duplicates(loop_results)
            self.loop_results = loop_results
        metadata = {
            "chunk_indices_unit": "timestep" if self.is_multiview else "image",
            "chunk_indices": [
                list(self._image_range_to_timestep_range(item))
                for item in self.chunk_indices
            ],
            "chunk_indices_image": [list(item) for item in self.chunk_indices],
            "loop_list": [list(item) for item in self.loop_list],
            "loop_image_score": list(getattr(self, "loop_image_score", [])),
            "loop_results": [
                [item[0], list(item[1]), item[2], list(item[3])]
                for item in loop_results
            ],
            "loop_chunk_files": list(getattr(self, "loop_chunk_files", [])),
            "loop_camera": self.loop_camera,
            "traj_camera": self.traj_camera,
            "active_camera_order": list(self.active_camera_order),
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "chunk_alignment": self.chunk_alignment,
            "loop_chunk_size": self.loop_chunk_size,
            "chunk_size_timesteps": self.chunk_size // len(self.active_camera_order) if self.is_multiview else self.chunk_size,
            "overlap_timesteps": self.overlap // len(self.active_camera_order) if self.is_multiview else self.overlap,
            "chunk_alignment_timesteps": self.chunk_alignment // len(self.active_camera_order) if self.is_multiview else self.chunk_alignment,
            "loop_chunk_timesteps": self.loop_chunk_size // len(self.active_camera_order) if self.is_multiview else self.loop_chunk_size,
            "num_images": len(self.img_list),
            "vggt_chunks": self.cache_file_records.get("vggt_chunks", {}),
            "vggt_loop_chunks": self.cache_file_records.get("vggt_loop_chunks", {}),
        }
        metadata_path = self._preopt_metadata_path()
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        with open(metadata_path, "w") as f:
            f.write(self._metadata_json_text(metadata))
        print(f"Chunk metadata saved to {metadata_path}")

    def load_optimization_input_metadata(self):
        metadata_path = self._preopt_metadata_path()
        if not os.path.exists(metadata_path):
            legacy_path = self._legacy_preopt_metadata_path()
            if os.path.exists(legacy_path):
                metadata_path = legacy_path
            else:
                raise FileNotFoundError(
                    f"Chunk metadata not found: {metadata_path}. "
                    "Run once with --build_features first."
                )
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        self.cache_file_records = {
            "loop_features": metadata.get("loop_features", {}),
            "vggt_chunks": metadata.get("vggt_chunks", {}),
            "vggt_loop_chunks": metadata.get("vggt_loop_chunks", {}),
        }
        self.active_camera_order = list(metadata.get("active_camera_order", self.active_camera_order))
        chunk_indices_unit = metadata.get("chunk_indices_unit", "image")
        if chunk_indices_unit == "timestep":
            self.chunk_indices = [
                self._timestep_range_to_image_range(tuple(item))
                for item in metadata["chunk_indices"]
            ]
        else:
            self.chunk_indices = [tuple(item) for item in metadata["chunk_indices"]]
        self.loop_list = [tuple(item) for item in metadata.get("loop_list", [])]
        self.loop_image_score = list(metadata.get("loop_image_score", []))
        self.loop_results = [
            (item[0], tuple(item[1]), item[2], tuple(item[3]))
            for item in metadata.get("loop_results", [])
        ]
        self.loop_chunk_files = list(metadata.get("loop_chunk_files", []))
        self.loop_camera = metadata.get("loop_camera", self.loop_camera)
        self.traj_camera = metadata.get("traj_camera", self.traj_camera)
        self.chunk_size = int(metadata.get("chunk_size", self.chunk_size))
        self.overlap = int(metadata.get("overlap", self.overlap))
        self.chunk_alignment = int(metadata.get("chunk_alignment", self.chunk_alignment))
        self.loop_chunk_size = int(metadata.get("loop_chunk_size", self.loop_chunk_size))
        print(f"Loaded chunk metadata from {metadata_path}")

    def build_chunk_indices(self):
        if self.overlap >= self.chunk_size:
            raise ValueError(f"[SETTING ERROR] Overlap ({self.overlap}) must be less than chunk size ({self.chunk_size})")
        if len(self.img_list) <= self.chunk_size:
            num_chunks = 1
            self.chunk_indices = [(0, len(self.img_list))]
        else:
            step = self.chunk_size - self.overlap
            num_chunks = (len(self.img_list) - self.overlap + step - 1) // step
            self.chunk_indices = []
            for i in range(num_chunks):
                start_idx = i * step
                end_idx = min(start_idx + self.chunk_size, len(self.img_list))
                self.chunk_indices.append((start_idx, end_idx))
        return num_chunks

    def collect_vggt_chunk_cache(self):
        num_chunks = self.build_chunk_indices()
        self.save_chunk_manifest()

        for batch_start in range(0, len(self.chunk_indices), self.chunk_batch_size):
            batch_indices = list(range(batch_start, min(batch_start + self.chunk_batch_size, len(self.chunk_indices))))
            print(f'[Progress]: {batch_indices[0]}-{batch_indices[-1]}/{len(self.chunk_indices)-1}')
            self.process_chunk_batch(batch_indices)
            torch.cuda.empty_cache()

        print(
            f"Processing {len(self.img_list)} images in {num_chunks} chunks of size {self.chunk_size} with {self.overlap} overlap")

    def load_vggt_chunk_cache(self):
        self.all_camera_poses = []
        self.all_camera_intrinsics = []
        self.sim3_list = []
        self.loop_sim3_list = []
        self.loop_predict_list = []

        for chunk_idx, chunk_range in enumerate(self.chunk_indices):
            chunk_path = os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy")
            if not os.path.exists(chunk_path):
                raise FileNotFoundError(
                    f"Missing cached VGGT chunk: {chunk_path}. "
                    "Run once with --build_features first."
                )
            chunk_data = np.load(chunk_path, allow_pickle=True).item()
            self.verify_cache_file(
                "vggt_chunks",
                f"chunk_{chunk_idx}",
                chunk_path,
                chunk_data["world_points"],
            )
            self.all_camera_poses.append((chunk_range, chunk_data["extrinsic"]))
            self.all_camera_intrinsics.append((chunk_range, chunk_data.get("intrinsic")))

    def collect_loop_vggt_cache(self):
        self.loop_predict_list = []
        if not self.loop_enable:
            return
        if not self.loop_list:
            self.loop_results = []
            self.loop_chunk_files = []
            print("No loop pairs detected; skipping loop VGGT chunk cache.")
            return

        print('Loop SIM(3) estimating...')
        loop_results = process_loop_list(self.chunk_indices,
                                         self.loop_list,
                                         half_window = int(self.loop_chunk_size / 2))
        loop_results = remove_duplicates(loop_results)
        self.loop_results = loop_results
        self.loop_chunk_files = []
        print(loop_results)
        # return e.g. (31, (1574, 1594), 2, (129, 149))
        for loop_idx, item in enumerate(loop_results):
            filename = self._loop_chunk_filename(loop_idx, item)
            single_chunk_predictions = self.process_single_chunk(
                item[1],
                range_2=item[3],
                is_loop=True,
                loop_filename=filename,
            )

            self.loop_predict_list.append((item, single_chunk_predictions))
            self.loop_chunk_files.append({
                "loop_index": loop_idx,
                "path": os.path.join("vggt", "loop_chunks", filename),
                "chunk_a": item[0],
                "range_a": list(item[1]),
                "chunk_b": item[2],
                "range_b": list(item[3]),
            })
            print(item)

    def load_loop_vggt_cache(self):
        self.loop_predict_list = []
        if not self.loop_enable:
            return

        if len(self.loop_results) == 0:
            print("No cached loop results; skipping loop chunk cache load.")
            return

        if len(self.loop_chunk_files) != len(self.loop_results):
            raise FileNotFoundError(
                "Cached loop metadata is incomplete: loop_results exist but loop_chunk_files do not match. "
                "Run --build_features again to cache loop VGGT chunks."
            )

        for loop_idx, (item, file_info) in enumerate(zip(self.loop_results, self.loop_chunk_files)):
            rel_path = file_info["path"] if isinstance(file_info, dict) else file_info
            if rel_path.startswith(f"vggt{os.sep}") or rel_path.startswith("vggt/"):
                loop_path = os.path.join(self.build_features_dir, rel_path)
            else:
                loop_path = os.path.join(self.vggt_cache_dir, rel_path)
            if not os.path.exists(loop_path):
                raise FileNotFoundError(
                    f"Missing cached loop VGGT chunk: {loop_path}. "
                    "Run --build_features again to cache loop VGGT chunks."
                )
            loop_data = np.load(loop_path, allow_pickle=True).item()
            self.verify_cache_file(
                "vggt_loop_chunks",
                Path(loop_path).stem,
                loop_path,
                loop_data["world_points"],
            )
            self.loop_predict_list.append((item, loop_data))

        print(f"Loaded {len(self.loop_predict_list)} cached loop VGGT chunks")
    
    def collect_preopt_data_for_optimization(self):
        self.collect_vggt_chunk_cache()
        self.collect_loop_vggt_cache()
        self.save_chunk_manifest()
        self.save_chunk_metadata()
        print("VGGT optimization inputs are ready; running Sim3/Rig-aware next.")

    def run_optimization_from_current_cache(self):
        # import pdb; pdb.set_trace()
        print("Aligning all the chunks...")
        for chunk_idx in range(len(self.chunk_indices)-1):

            print(f"Aligning {chunk_idx} and {chunk_idx+1} (Total {len(self.chunk_indices)-1})")
            chunk_data1 = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy"), allow_pickle=True).item()
            chunk_data2 = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx+1}.npy"), allow_pickle=True).item()
            point_map1, point_map2, conf1, conf2, mask = self._build_overlap_alignment_inputs(
                chunk_data1,
                chunk_data2,
            )
            pose_points1, pose_points2, pose_point_weights = self._build_overlap_pose_constraints(
                chunk_data1,
                chunk_data2,
            )
            depth_points1, depth_conf1, depth_points2, depth_conf2 = self._build_overlap_depth_constraints(
                chunk_data1,
                chunk_data2,
            )

            if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                conf_threshold = _compute_loose_alignment_conf_threshold(conf1, conf2, self.config)
            else:
                conf_threshold = -1.0
            s, R, t = weighted_align_point_maps(point_map1, 
                                                conf1, 
                                                point_map2, 
                                                conf2,
                                                mask,
                                                conf_threshold=conf_threshold,
                                                config=self.config,
                                                pose_points1=pose_points1,
                                                pose_points2=pose_points2,
                                                pose_point_weights=pose_point_weights,
                                                depth_point_map1=depth_points1,
                                                depth_conf1=depth_conf1,
                                                depth_point_map2=depth_points2,
                                                depth_conf2=depth_conf2,
                                                depth_mask=mask)
            if conf_threshold >= 0.0:
                mean_error = compute_alignment_error(point_map1, conf1, point_map2, conf2, conf_threshold, s, R, t)
                trigger_error = float(
                    self.config['Model']['Pointcloud_Save'].get('align_percentile_trigger_error', 0.08)
                )
                percentile = self.config['Model']['Pointcloud_Save'].get('align_conf_threshold_percentile')
                if percentile is not None and mean_error > trigger_error:
                    strict_threshold = _compute_strict_alignment_conf_threshold(conf1, conf2, self.config)
                    print(
                        f"[Align] retry with strict confidence threshold: "
                        f"loose_error={mean_error:.6g} trigger={trigger_error:.6g} "
                        f"loose_threshold={conf_threshold:.6g} strict_threshold={strict_threshold:.6g}"
                    )
                    s_strict, R_strict, t_strict = weighted_align_point_maps(
                        point_map1,
                        conf1,
                        point_map2,
                        conf2,
                        mask,
                        conf_threshold=strict_threshold,
                        config=self.config,
                        pose_points1=pose_points1,
                        pose_points2=pose_points2,
                        pose_point_weights=pose_point_weights,
                        depth_point_map1=depth_points1,
                        depth_conf1=depth_conf1,
                        depth_point_map2=depth_points2,
                        depth_conf2=depth_conf2,
                        depth_mask=mask,
                    )
                    strict_error = compute_alignment_error(
                        point_map1, conf1, point_map2, conf2, strict_threshold, s_strict, R_strict, t_strict
                    )
                    if strict_error < mean_error:
                        print(f"[Align] accepted strict candidate: {mean_error:.6g} -> {strict_error:.6g}")
                        conf_threshold = strict_threshold
                        s, R, t = s_strict, R_strict, t_strict
                    else:
                        print(f"[Align] kept loose candidate: {mean_error:.6g} <= {strict_error:.6g}")
            print("Estimated Scale:", s)
            print("Estimated Rotation:\n", R)
            print("Estimated Translation:", t)

            self.sim3_list.append((s, R, t))


        if self.loop_enable:
            for item in self.loop_predict_list:
                chunk_idx_a = item[0][0]
                chunk_idx_b = item[0][2]
                chunk_a_range = item[0][1]
                chunk_b_range = item[0][3]

                print('chunk_a align')
                point_map_loop = item[1]['world_points'][:chunk_a_range[1] - chunk_a_range[0]]
                conf_loop = item[1]['world_points_conf'][:chunk_a_range[1] - chunk_a_range[0]]
                chunk_a_rela_begin = chunk_a_range[0] - self.chunk_indices[chunk_idx_a][0]
                chunk_a_rela_end = chunk_a_rela_begin + chunk_a_range[1] - chunk_a_range[0]
                print(self.chunk_indices[chunk_idx_a])
                print(chunk_a_range)
                print(chunk_a_rela_begin, chunk_a_rela_end)
                chunk_data_a = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx_a}.npy"), allow_pickle=True).item()
                
                point_map_a = chunk_data_a['world_points'][chunk_a_rela_begin:chunk_a_rela_end]
                conf_a = chunk_data_a['world_points_conf'][chunk_a_rela_begin:chunk_a_rela_end]

                if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                    conf_threshold = _compute_loose_alignment_conf_threshold(conf_a, conf_loop, self.config)
                else:
                    conf_threshold = -1.0
                mask = None
                if item[1]['mask'] is not None:
                    mask_loop = item[1]['mask'][:chunk_a_range[1] - chunk_a_range[0]]
                    mask_a = chunk_data_a['mask'][chunk_a_rela_begin:chunk_a_rela_end]
                    mask = mask_loop.squeeze() & mask_a.squeeze()
                pose_points_a, pose_points_loop, pose_weights_a = self._build_range_pose_constraints(
                    chunk_data_a,
                    chunk_a_rela_begin,
                    chunk_a_rela_end,
                    item[1],
                    0,
                    chunk_a_range[1] - chunk_a_range[0],
                )
                depth_points_a, depth_conf_a, depth_points_loop, depth_conf_loop = self._build_range_depth_constraints(
                    chunk_data_a,
                    chunk_a_rela_begin,
                    chunk_a_rela_end,
                    item[1],
                    0,
                    chunk_a_range[1] - chunk_a_range[0],
                )
                s_a, R_a, t_a = weighted_align_point_maps(point_map_a, 
                                                          conf_a, 
                                                          point_map_loop, 
                                                          conf_loop,
                                                          mask,
                                                          conf_threshold=conf_threshold,
                                                          config=self.config,
                                                          pose_points1=pose_points_a,
                                                          pose_points2=pose_points_loop,
                                                          pose_point_weights=pose_weights_a,
                                                          depth_point_map1=depth_points_a,
                                                          depth_conf1=depth_conf_a,
                                                          depth_point_map2=depth_points_loop,
                                                          depth_conf2=depth_conf_loop,
                                                          depth_mask=mask)
                print("Estimated Scale:", s_a)
                print("Estimated Rotation:\n", R_a)
                print("Estimated Translation:", t_a)

                print('chunk_a align')
                point_map_loop = item[1]['world_points'][-chunk_b_range[1] + chunk_b_range[0]:]
                conf_loop = item[1]['world_points_conf'][-chunk_b_range[1] + chunk_b_range[0]:]
                chunk_b_rela_begin = chunk_b_range[0] - self.chunk_indices[chunk_idx_b][0]
                chunk_b_rela_end = chunk_b_rela_begin + chunk_b_range[1] - chunk_b_range[0]
                print(self.chunk_indices[chunk_idx_b])
                print(chunk_b_range)
                print(chunk_b_rela_begin, chunk_b_rela_end)
                chunk_data_b = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx_b}.npy"), allow_pickle=True).item()
                
                point_map_b = chunk_data_b['world_points'][chunk_b_rela_begin:chunk_b_rela_end]
                conf_b = chunk_data_b['world_points_conf'][chunk_b_rela_begin:chunk_b_rela_end]

                if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                    conf_threshold = _compute_loose_alignment_conf_threshold(conf_b, conf_loop, self.config)
                else:
                    conf_threshold = -1.0
                mask = None
                if item[1]['mask'] is not None:
                    mask_loop = item[1]['mask'][-chunk_b_range[1] + chunk_b_range[0]:]
                    mask_b = chunk_data_b['mask'][chunk_b_rela_begin:chunk_b_rela_end]
                    mask = mask_loop.squeeze() & mask_b.squeeze()
                loop_b_len = chunk_b_range[1] - chunk_b_range[0]
                loop_extrinsic_count = len(item[1]["extrinsic"]) if "extrinsic" in item[1] else 0
                pose_points_b, pose_points_loop, pose_weights_b = self._build_range_pose_constraints(
                    chunk_data_b,
                    chunk_b_rela_begin,
                    chunk_b_rela_end,
                    item[1],
                    loop_extrinsic_count - loop_b_len,
                    loop_extrinsic_count,
                )
                depth_points_b, depth_conf_b, depth_points_loop, depth_conf_loop = self._build_range_depth_constraints(
                    chunk_data_b,
                    chunk_b_rela_begin,
                    chunk_b_rela_end,
                    item[1],
                    loop_extrinsic_count - loop_b_len,
                    loop_extrinsic_count,
                )
                s_b, R_b, t_b = weighted_align_point_maps(point_map_b, 
                                                          conf_b, 
                                                          point_map_loop, 
                                                          conf_loop,
                                                          mask,
                                                          conf_threshold=conf_threshold,
                                                          config=self.config,
                                                          pose_points1=pose_points_b,
                                                          pose_points2=pose_points_loop,
                                                          pose_point_weights=pose_weights_b,
                                                          depth_point_map1=depth_points_b,
                                                          depth_conf1=depth_conf_b,
                                                          depth_point_map2=depth_points_loop,
                                                          depth_conf2=depth_conf_loop,
                                                          depth_mask=mask)
                print("Estimated Scale:", s_b)
                print("Estimated Rotation:\n", R_b)
                print("Estimated Translation:", t_b)

                print('a -> b SIM 3')
                s_ab, R_ab, t_ab = compute_sim3_ab((s_a, R_a, t_a), (s_b, R_b, t_b))
                print("Estimated Scale:", s_ab)
                print("Estimated Rotation:\n", R_ab)
                print("Estimated Translation:", t_ab)

                self.loop_sim3_list.append((chunk_idx_a, chunk_idx_b, (s_ab, R_ab, t_ab)))


        if self.loop_enable:
            input_abs_poses = self.loop_optimizer.sequential_to_absolute_poses(self.sim3_list)
            self.sim3_list = self.loop_optimizer.optimize(self.sim3_list, self.loop_sim3_list)
            optimized_abs_poses = self.loop_optimizer.sequential_to_absolute_poses(self.sim3_list)

            def extract_xyz(pose_tensor):
                poses = pose_tensor.cpu().numpy()
                return poses[:, 0], poses[:, 1], poses[:, 2]
            
            x0, _, y0 = extract_xyz(input_abs_poses)
            x1, _, y1 = extract_xyz(optimized_abs_poses)

            # Visual in png format
            plt.figure(figsize=(8, 6))
            plt.plot(x0, y0, 'o--', alpha=0.45, label='Before Optimization')
            plt.plot(x1, y1, 'o-', label='After Optimization')
            for i, j, _ in self.loop_sim3_list:
                plt.plot([x0[i], x0[j]], [y0[i], y0[j]], 'r--', alpha=0.25, label='Loop (Before)' if i == 5 else "")
                plt.plot([x1[i], x1[j]], [y1[i], y1[j]], 'g-', alpha=0.35, label='Loop (After)' if i == 5 else "")
            plt.gca().set_aspect('equal')
            plt.title("Sim3 Loop Closure Optimization")
            plt.xlabel("x")
            plt.ylabel("z")
            plt.legend()
            plt.grid(True)
            plt.axis("equal")
            save_path = os.path.join(self.output_dir, 'sim3_opt_result.png')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        rig_aware_result = optimize_rig_aware_from_runner(self, self.sim3_list)

        print('Apply alignment')
        if rig_aware_result is not None:
            self.sim3_list = rig_aware_result["absolute_sim3"][1:]
        else:
            self.sim3_list = accumulate_sim3_transforms(self.sim3_list)

        chunk_data_first = np.load(os.path.join(self.result_unaligned_dir, "chunk_0.npy"),
                                      allow_pickle=True).item()
        os.makedirs(self.result_aligned_dir, exist_ok=True)
        np.save(os.path.join(self.result_aligned_dir, "chunk_0.npy"), chunk_data_first)

        for chunk_idx in range(len(self.chunk_indices) - 1):
            print(f'Applying {chunk_idx + 1} -> {chunk_idx} (Total {len(self.chunk_indices) - 1})')
            s, R, t = self.sim3_list[chunk_idx]

            chunk_data = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx + 1}.npy"),
                                     allow_pickle=True).item()

            chunk_data['world_points'] = apply_sim3_direct(chunk_data['world_points'], s, R, t)

            aligned_path = os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx + 1}.npy")
            os.makedirs(os.path.dirname(aligned_path), exist_ok=True)
            np.save(aligned_path, chunk_data)

        all_poses, all_intrinsics, traj_camera = self.build_aligned_camera_poses()
        self.save_aligned_pointclouds()
        self.save_camera_poses(all_poses, all_intrinsics, traj_camera)
        
        print('Done.')

    def run_build_features(self):
        print(f"Loading images from {self.img_dir}...")
        self.load_image_list()
        self.build_chunk_indices()
        if self.loop_enable:
            self.build_loop_feature_cache()
        if hasattr(self, "loop_detector"):
            del self.loop_detector
        torch.cuda.empty_cache()

        print('Loading model...')
        self.model.load()

        if self.config['Model']['calib']:
            calib_path = Path(self.img_dir).parent / 'calib.txt'
            k, p2_matrix = extract_p2_k_matrix(calib_path)
            self.model.k = k

        self.collect_vggt_chunk_cache()
        self.collect_loop_vggt_cache()
        self.save_chunk_manifest()
        self.save_chunk_metadata()

        del self.model # Save GPU Memory
        torch.cuda.empty_cache()

    def run_optimize(self):
        print(f"Loading images from {self.img_dir}...")
        self.load_image_list()
        self.load_optimization_input_metadata()
        self.load_vggt_chunk_cache()
        if self.loop_enable:
            self.load_loop_vggt_cache()

        self.run_optimization_from_current_cache()

    def run_full(self):
        print(f"Loading images from {self.img_dir}...")
        self.load_image_list()

        if self.loop_enable:
            self.get_loop_pairs()

            if self.useDBoW:
                self.retrieval.close()  # Save CPU Memory
                gc.collect()
            else:
                del self.loop_detector  # Save GPU Memory
        torch.cuda.empty_cache()
        print('Loading model...')
        self.model.load()

        if self.config['Model']['calib']:
            calib_path = Path(self.img_dir).parent / 'calib.txt'
            k, p2_matrix = extract_p2_k_matrix(calib_path)
            self.model.k = k

        self.collect_preopt_data_for_optimization()

        del self.model # Save GPU Memory
        torch.cuda.empty_cache()

        self.run_optimization_from_current_cache()

    def run(self, build_features=False, optimize=False):
        if optimize:
            self.run_optimize()
        elif build_features:
            self.run_build_features()
        else:
            self.run_full()

    def build_aligned_camera_poses(self):
        all_poses = [None] * len(self.img_list)
        all_intrinsics = [None] * len(self.img_list)

        first_chunk_range, first_chunk_extrinsics = self.all_camera_poses[0]
        _, first_chunk_intrinsics = self.all_camera_intrinsics[0]
        for i, idx in enumerate(range(first_chunk_range[0], first_chunk_range[1])):
            c2w = first_chunk_extrinsics[i]
            all_poses[idx] = c2w
            if first_chunk_intrinsics is not None:
                all_intrinsics[idx] = first_chunk_intrinsics[i]

        for chunk_idx in range(1, len(self.all_camera_poses)):
            chunk_range, chunk_extrinsics = self.all_camera_poses[chunk_idx]
            _, chunk_intrinsics = self.all_camera_intrinsics[chunk_idx]
            s, R, t = self.sim3_list[
                chunk_idx - 1]  # When call self.save_camera_poses(), all the sim3 are aligned to the first chunk.

            S = np.eye(4)
            S[:3, :3] = s * R
            S[:3, 3] = t

            for i, idx in enumerate(range(chunk_range[0], chunk_range[1])):
                c2w = chunk_extrinsics[i]  #

                transformed_c2w = S @ c2w  # Be aware of the left multiplication!
                transformed_c2w[:3, :3] /= s  # Normalize rotation

                all_poses[idx] = transformed_c2w
                if chunk_intrinsics is not None:
                    all_intrinsics[idx] = chunk_intrinsics[i]

        traj_camera = self._resolve_active_camera(self.traj_camera)
        if traj_camera is None:
            raise ValueError(
                f"[MULTIVIEW ERROR] trajectory camera '{self.traj_camera}' was not found in "
                f"{self.active_camera_order}"
            )

        return all_poses, all_intrinsics, traj_camera

    def save_aligned_pointclouds(self):
        for chunk_idx in range(len(self.chunk_indices)):
            chunk_data = np.load(
                os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx}.npy"),
                allow_pickle=True,
            ).item()
            self.save_chunk_pointcloud(chunk_data, chunk_idx, self.pcd_dir)

    def save_camera_poses(self, all_poses, all_intrinsics, traj_camera):
        '''
        Save camera poses from all chunks to txt and ply files
        - txt file: Each line contains a 4x4 C2W matrix flattened into 16 numbers
        - ply file: Camera poses visualized as points with different colors for each chunk
        '''
        chunk_colors = [
            [255, 0, 0],  # Red
            [0, 255, 0],  # Green
            [0, 0, 255],  # Blue
            [255, 255, 0],  # Yellow
            [255, 0, 255],  # Magenta
            [0, 255, 255],  # Cyan
            [128, 0, 0],  # Dark Red
            [0, 128, 0],  # Dark Green
            [0, 0, 128],  # Dark Blue
            [128, 128, 0],  # Olive
        ]
        print("Saving all camera poses to txt file...")

        all_poses_path = os.path.join(self.output_dir, 'camera_poses_all_views.txt')
        os.makedirs(os.path.dirname(all_poses_path), exist_ok=True)
        with open(all_poses_path, 'w') as f:
            for pose in all_poses:
                flat_pose = pose.flatten()
                f.write(' '.join([str(x) for x in flat_pose]) + '\n')
        print(f"All camera poses saved to {all_poses_path}")

        if all_intrinsics[0] is not None:
            all_intrinsics_path = os.path.join(self.output_dir, 'intrinsic_all_views.txt')
            with open(all_intrinsics_path, 'w') as f:
                for intrinsic in all_intrinsics:
                    fx = intrinsic[0, 0]
                    fy = intrinsic[1, 1]
                    cx = intrinsic[0, 2]
                    cy = intrinsic[1, 2]
                    f.write(f'{fx} {fy} {cx} {cy}\n')
            print(f"All camera intrinsics saved to {all_intrinsics_path}")

        traj_indices = [
            idx for idx, meta in enumerate(self.img_meta)
            if meta["camera"] == traj_camera
        ]
        traj_poses = [all_poses[idx] for idx in traj_indices]
        traj_intrinsics = [all_intrinsics[idx] for idx in traj_indices]
        if any(pose is None for pose in traj_poses):
            raise RuntimeError(f"Missing aligned pose for trajectory camera '{traj_camera}'")

        poses_path = os.path.join(self.output_dir, 'camera_poses.txt')
        with open(poses_path, 'w') as f:
            for pose in traj_poses:
                flat_pose = pose.flatten()
                f.write(' '.join([str(x) for x in flat_pose]) + '\n')
        print(f"Trajectory poses for camera '{traj_camera}' saved to {poses_path}")

        if traj_intrinsics and traj_intrinsics[0] is not None:
            intrinsics_path = os.path.join(self.output_dir, 'intrinsic.txt')
            with open(intrinsics_path, 'w') as f:
                for intrinsic in traj_intrinsics:
                    fx = intrinsic[0, 0]
                    fy = intrinsic[1, 1]
                    cx = intrinsic[0, 2]
                    cy = intrinsic[1, 2]
                    f.write(f'{fx} {fy} {cx} {cy}\n')
            print(f"Trajectory intrinsics for camera '{traj_camera}' saved to {intrinsics_path}")

        ply_path = os.path.join(self.output_dir, 'camera_poses.ply')
        with open(ply_path, 'w') as f:
            # Write PLY header
            f.write('ply\n')
            f.write('format ascii 1.0\n')
            f.write(f'element vertex {len(traj_poses)}\n')
            f.write('property float x\n')
            f.write('property float y\n')
            f.write('property float z\n')
            f.write('property uchar red\n')
            f.write('property uchar green\n')
            f.write('property uchar blue\n')
            f.write('end_header\n')

            color = chunk_colors[0]
            for pose in traj_poses:
                position = pose[:3, 3]
                f.write(f'{position[0]} {position[1]} {position[2]} {color[0]} {color[1]} {color[2]}\n')

        print(f"Trajectory visualization for camera '{traj_camera}' saved to {ply_path}")

    def close(self):
        '''
            Clean up temporary files and calculate reclaimed disk space.
            
            This method deletes all temporary files generated during processing from three directories:
            - Unaligned results
            - Aligned results
            - Loop results
            
            ~50 GiB for 4500-frame KITTI 00, 
            ~35 GiB for 2700-frame KITTI 05, 
            or ~5 GiB for 300-frame short seq.
        '''
        if not self.delete_temp_files:
            return
        
        total_space = 0

        print(f'Deleting the temp files under {self.result_unaligned_dir}')
        for filename in os.listdir(self.result_unaligned_dir):
            file_path = os.path.join(self.result_unaligned_dir, filename)
            if os.path.isfile(file_path):
                total_space += os.path.getsize(file_path)
                os.remove(file_path)

        print(f'Deleting the temp files under {self.result_aligned_dir}')
        for filename in os.listdir(self.result_aligned_dir):
            file_path = os.path.join(self.result_aligned_dir, filename)
            if os.path.isfile(file_path):
                total_space += os.path.getsize(file_path)
                os.remove(file_path)

        print(f'Deleting the temp files under {self.result_loop_dir}')
        for filename in os.listdir(self.result_loop_dir):
            file_path = os.path.join(self.result_loop_dir, filename)
            if os.path.isfile(file_path):
                total_space += os.path.getsize(file_path)
                os.remove(file_path)

        if self.loop_detection_dir and os.path.isdir(self.loop_detection_dir):
            print(f'Deleting the temp files under {self.loop_detection_dir}')
            for filename in os.listdir(self.loop_detection_dir):
                file_path = os.path.join(self.loop_detection_dir, filename)
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    if os.path.isfile(file_path) and not os.path.islink(file_path):
                        total_space += os.path.getsize(file_path)
                    os.remove(file_path)
            os.rmdir(self.loop_detection_dir)
        print('Deleting temp files done.')

        print(f"Saved disk space: {total_space/1024/1024/1024:.4f} GiB")

def copy_file(src_path, dst_dir):
    try:
        os.makedirs(dst_dir, exist_ok=True)
        
        dst_path = os.path.join(dst_dir, os.path.basename(src_path))
        
        shutil.copy2(src_path, dst_path)
        print(f"config yaml file has been copied to: {dst_path}")
        return dst_path
        
    except FileNotFoundError:
        print("File Not Found")
    except PermissionError:
        print("Permission Error")
    except Exception as e:
        print(f"Copy Error: {e}")

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='VGGT-Long multiview. Reconstructs synchronized camera rigs and writes a selected trajectory camera.')
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Parent image path containing 5 camera subfolders')
    parser.add_argument('--config', type=str, required=False, default='./configs/base_config.yaml',
                        help='config path')
    parser.add_argument('--camera_order', type=str, required=False,
                        default=None,
                        help='Comma-separated camera folder order for multiview input. Overrides Model.camera_order.')
    parser.add_argument('--loop_camera', type=str, required=False, default=None,
                        help='Camera folder name used for loop closure detection in multiview input')
    parser.add_argument('--traj_camera', type=str, required=False, default=None,
                        help='Camera folder name whose poses are written to camera_poses.txt')
    parser.add_argument('--save_dir', type=str, required=False, default=None,
                        help='Directory where this run will be written. Defaults to exps/<image_dir>/<time>.')
    parser.add_argument('--disable_sky_mask', action='store_true',
                        help='Disable non-sky masking. By default, sky mask is applied like TALO.')
    parser.add_argument('--build_features', action='store_true',
                        help='Cache loop detection outputs plus regular and loop VGGT chunks for offline optimization.')
    parser.add_argument('--optimize', action='store_true',
                        help='Load cached build_features outputs and run Sim3/Rig-aware without DINO or VGGT inference.')
    args = parser.parse_args()
    if args.build_features and args.optimize:
        parser.error("--build_features and --optimize are mutually exclusive.")

    config = load_config(args.config)
    model_config = config.get('Model', {})
    camera_order = args.camera_order if args.camera_order is not None else model_config.get('camera_order')
    loop_camera = args.loop_camera if args.loop_camera is not None else model_config.get('loop_camera', 'FRONT')
    traj_camera = args.traj_camera if args.traj_camera is not None else model_config.get('traj_camera', 'FRONT')
    disable_sky_mask = bool(config.get('Model', {}).get('disable_sky_mask', False) or args.disable_sky_mask)

    image_dir = args.image_dir
    if args.save_dir is not None:
        save_dir = args.save_dir
    else:
        current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        exp_dir = './exps'
        save_dir = os.path.join(
            exp_dir, image_dir.replace("/", "_"), current_datetime
        )

    if not os.path.exists(save_dir): 
        os.makedirs(save_dir)
    print(f'The exp will be saved under dir: {save_dir}')
    copy_file(args.config, save_dir)

    if config['Model']['align_method'] == 'numba':
        warmup_numba()

    if args.build_features:
        vggt_long = VGGT_Long(
            image_dir,
            save_dir,
            config,
            camera_order=camera_order,
            loop_camera=loop_camera,
            traj_camera=traj_camera,
            use_sky_mask=not disable_sky_mask,
        )
        vggt_long.run_build_features()
        del vggt_long
        torch.cuda.empty_cache()
        gc.collect()
        print("Feature/chunk cache is ready. Run again with --optimize and the same --save_dir.")
        sys.exit()

    if args.optimize:
        vggt_long = VGGT_Long(
            image_dir,
            save_dir,
            config,
            camera_order=camera_order,
            loop_camera=loop_camera,
            traj_camera=traj_camera,
            use_sky_mask=not disable_sky_mask,
        )
        vggt_long.run_optimize()
        del vggt_long
        torch.cuda.empty_cache()
        gc.collect()
    else:
        vggt_long = VGGT_Long(
            image_dir,
            save_dir,
            config,
            camera_order=camera_order,
            loop_camera=loop_camera,
            traj_camera=traj_camera,
            use_sky_mask=not disable_sky_mask,
        )
        vggt_long.run_full()
        vggt_long.close()
        del vggt_long
        torch.cuda.empty_cache()
        gc.collect()

    optimize_config = config.get('Offline', {}).get('optimize', {})
    pcd_dir = optimize_config.get('pcd_dir', 'optimize/pcd')
    all_ply_path = os.path.join(save_dir, pcd_dir, 'combined_pcd.ply')
    input_dir = os.path.join(save_dir, pcd_dir)
    print("Saving all the point clouds")
    merge_ply_files(input_dir, all_ply_path)
    print('All done.')
    sys.exit()
