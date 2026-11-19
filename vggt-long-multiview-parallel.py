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

from base_models.base_model import VGGTAdapter,VGGTOmegaAdapter,Pi3Adapter,MapAnythingAdapter
from loop_utils.visual_util import segment_sky, download_file_from_url

from loop_utils.sim3loop import Sim3LoopOptimizer
from loop_utils.sim3utils import *
from rig_aware.optimizer import optimize_rig_aware_from_runner
from rig_aware.refusion import transform_frame_points
from datetime import datetime

from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from loop_utils.config_utils import load_config
from pathlib import Path
from utils.chunking import build_timestep_chunks, normalize_overlap_mode, shared_local_indices

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
DEFAULT_CAMERA_ORDER = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")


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


def _preprocess_omega_boolean_mask(mask, final_hw, mode="balanced", image_resolution=512, patch_size=16):
    """Apply the official VGGT-Omega crop, resize, and common-canvas padding."""
    height, width = mask.shape[:2]
    aspect_ratio = height / max(width, 1)
    if aspect_ratio < 0.5:
        crop_width = min(width, max(1, int(round(height / 0.5))))
        left = max((width - crop_width) // 2, 0)
        mask = mask[:, left:left + crop_width]
    elif aspect_ratio > 2.0:
        crop_height = min(height, max(1, int(round(width * 2.0))))
        top = max((height - crop_height) // 2, 0)
        mask = mask[top:top + crop_height]

    height, width = mask.shape[:2]
    aspect_ratio = height / max(width, 1)
    if mode == "balanced":
        token_number = (image_resolution // patch_size) ** 2
        width_patches = max(1, int(np.round(np.sqrt(token_number / aspect_ratio))))
        height_patches = max(1, int(np.round(token_number / width_patches)))
        target_h, target_w = height_patches * patch_size, width_patches * patch_size
    elif mode == "max_size":
        if aspect_ratio >= 1.0:
            target_h = image_resolution
            target_w = max(patch_size, int(np.round(image_resolution / aspect_ratio / patch_size)) * patch_size)
        else:
            target_w = image_resolution
            target_h = max(patch_size, int(np.round(image_resolution * aspect_ratio / patch_size)) * patch_size)
    else:
        raise ValueError(f"Unsupported VGGT-Omega preprocess mode: {mode}")

    resized = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    final_h, final_w = final_hw
    pad_h, pad_w = final_h - target_h, final_w - target_w
    if pad_h < 0 or pad_w < 0:
        return cv2.resize(resized.astype(np.uint8), (final_w, final_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return np.pad(
        resized,
        ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
        constant_values=False,
    )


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
        self.overlap_mode = normalize_overlap_mode(
            self.config['Model'].get('overlap_mode', 'continuous')
        )
        self.non_continuous_dilation = int(
            self.config['Model'].get('non_continuous_dilation', 2)
        )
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
        self.output_dir = save_dir

        self.result_unaligned_dir = os.path.join(save_dir, '_tmp_results_unaligned')
        self.result_aligned_dir = os.path.join(save_dir, '_tmp_results_aligned')
        self.result_loop_dir = os.path.join(save_dir, '_tmp_results_loop')
        self.pcd_dir = os.path.join(save_dir, 'pcd')
        self.pcd_unaligned_dir = os.path.join(save_dir, 'pcd_unaligned')
        os.makedirs(self.result_unaligned_dir, exist_ok=True)
        os.makedirs(self.result_aligned_dir, exist_ok=True)
        os.makedirs(self.result_loop_dir, exist_ok=True)
        os.makedirs(self.pcd_dir, exist_ok=True)
        os.makedirs(self.pcd_unaligned_dir, exist_ok=True)
        
        self.all_camera_poses = []
        self.all_camera_intrinsics = [] 
        
        self.delete_temp_files = self.config['Model']['delete_temp_files']

        if self.config['Weights']['model'] == 'VGGT':
            self.model = ParallelVGGTAdapter(self.config)
        elif self.config['Weights']['model'] == 'VGGT-Omega':
            self.model = VGGTOmegaAdapter(self.config)
        elif self.config['Weights']['model'] == 'Pi3':
            self.model = Pi3Adapter(self.config)
        elif self.config['Weights']['model'] in ('Map', 'Mapanything'):
            self.model = MapAnythingAdapter(self.config)
        else:
            raise ValueError(f"Unsupported model: {self.config['Weights']['model']}. ")

        self.chunk_indices = None # bounding ranges, retained for loop detection
        self.chunk_frame_indices = None # exact ordered image indices used by each chunk

        self.loop_list = [] # e.g. [(1584, 139), ...]

        self.loop_optimizer = Sim3LoopOptimizer(self.config)

        self.sim3_list = [] # [(s [1,], R [3,3], T [3,]), ...]

        self.loop_sim3_list = [] # [(chunk_idx_a, chunk_idx_b, s [1,], R [3,3], T [3,]), ...]

        self.loop_predict_list = []

        self.loop_enable = self.config['Model']['loop_enable']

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
        self.overlap_mode = normalize_overlap_mode(model_config.get("overlap_mode", self.overlap_mode))
        self.non_continuous_dilation = int(
            model_config.get("non_continuous_dilation", self.non_continuous_dilation)
        )
        if self.non_continuous_dilation < 1:
            raise ValueError("Model.non_continuous_dilation must be at least 1")
        if self.overlap_mode == "non_continuous" and self.loop_enable:
            # The existing loop-closure code addresses local data through continuous
            # [begin, end) ranges.  It must not silently align the wrong observations.
            print(
                "[OVERLAP WARNING] loop closure is disabled for non_continuous overlap; "
                "sequential chunk alignment and rig-aware optimization remain enabled."
            )
            self.loop_enable = False

        if chunk_timesteps is not None:
            self.chunk_size = int(chunk_timesteps) * num_cameras
        if overlap_timesteps is not None:
            self.overlap = int(overlap_timesteps) * num_cameras
        if chunk_alignment_timesteps is not None:
            self.chunk_alignment = int(chunk_alignment_timesteps) * num_cameras
        else:
            self.chunk_alignment = int(model_config.get("chunk_alignment", self.overlap))

        if self.overlap % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] overlap={self.overlap} is not divisible by "
                f"{num_cameras} cameras; chunk overlap may split a timestep."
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
            f"Multiview chunk settings: overlap_mode={self.overlap_mode}, "
            f"dilation={self.non_continuous_dilation}, "
            f"chunk_size={self.chunk_size} images "
            f"({self.chunk_size / num_cameras:g} timestamps), overlap={self.overlap} images "
            f"({self.overlap / num_cameras:g} timestamps), chunk_alignment={self.chunk_alignment} images "
            f"({self.chunk_alignment / num_cameras:g} timestamps)"
        )

    def _chunk_image_indices(self, chunk_idx):
        if self.chunk_frame_indices is not None:
            return self.chunk_frame_indices[chunk_idx]
        start_idx, end_idx = self.chunk_indices[chunk_idx]
        return list(range(start_idx, end_idx))

    def _chunk_image_paths(self, chunk_idx):
        return [self.img_list[idx] for idx in self._chunk_image_indices(chunk_idx)]

    def _overlap_local_indices(self, chunk_idx):
        indices_a = self._chunk_image_indices(chunk_idx)
        indices_b = self._chunk_image_indices(chunk_idx + 1)
        local_a, local_b = shared_local_indices(indices_a, indices_b)
        if len(local_a) < self.chunk_alignment:
            raise ValueError(
                f"Chunks {chunk_idx} and {chunk_idx + 1} share {len(local_a)} images, "
                f"fewer than chunk_alignment={self.chunk_alignment}"
            )
        if len(local_a) == self.chunk_alignment:
            return local_a, local_b
        if self.overlap_mode == "continuous":
            # Preserve the previous implementation: use the latest part of the
            # contiguous overlap when alignment_count < overlap_count.
            return local_a[-self.chunk_alignment:], local_b[-self.chunk_alignment:]

        # Select complete synchronized timestamps, distributed over the overlap.
        num_cameras = len(self.active_camera_order) if self.is_multiview else 1
        shared_global = [indices_a[idx] for idx in local_a]
        groups = [
            list(range(start, min(start + num_cameras, len(shared_global))))
            for start in range(0, len(shared_global), num_cameras)
        ]
        group_limit = self.chunk_alignment // num_cameras
        if group_limit == 1:
            chosen_groups = [groups[len(groups) // 2]]
        else:
            chosen_groups = [
                groups[round(idx * (len(groups) - 1) / (group_limit - 1))]
                for idx in range(group_limit)
            ]
        chosen = [idx for group in chosen_groups for idx in group]
        return [local_a[idx] for idx in chosen], [local_b[idx] for idx in chosen]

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

        manifest_path = os.path.join(self.output_dir, "multiview_frame_manifest.csv")
        with open(manifest_path, "w") as f:
            f.write("pcd_file,chunk_idx,time_idx,stem,image_names_ordered\n")
            num_cameras = len(self.active_camera_order)
            for chunk_idx in range(len(self.chunk_indices)):
                pcd_file = f"{chunk_idx}_pcd.ply"
                image_indices = self._chunk_image_indices(chunk_idx)
                for group_start in range(0, len(image_indices), num_cameras):
                    group_indices = image_indices[group_start:group_start + num_cameras]
                    group_meta = [self.img_meta[idx] for idx in group_indices]
                    group_paths = [self.img_list[idx] for idx in group_indices]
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

        manifest_path = os.path.join(self.output_dir, "chunk_manifest.txt")
        with open(manifest_path, "w") as f:
            f.write(f"camera_order: {','.join(self.active_camera_order)}\n")
            f.write(f"chunk_size_images: {self.chunk_size}\n")
            f.write(f"overlap_images: {self.overlap}\n")
            f.write(f"chunk_alignment_images: {self.chunk_alignment}\n")
            f.write(f"overlap_mode: {self.overlap_mode}\n")
            f.write(f"non_continuous_dilation: {self.non_continuous_dilation}\n")
            f.write(f"num_cameras: {len(self.active_camera_order)}\n\n")
            for chunk_idx in range(len(self.chunk_indices)):
                image_indices = self._chunk_image_indices(chunk_idx)
                first_meta = self.img_meta[image_indices[0]]
                last_meta = self.img_meta[image_indices[-1]]
                f.write(
                    f"chunk {chunk_idx}: image_indices={image_indices} "
                    f"time_idx=[{first_meta['time_idx']},{last_meta['time_idx']}] "
                    f"stem=[{first_meta['stem']},{last_meta['stem']}]\n"
                )
                f.write(
                    f"  first: {first_meta['time_idx']} {first_meta['camera']} {first_meta['stem']}\n"
                )
                f.write(
                    f"  last:  {last_meta['time_idx']} {last_meta['camera']} {last_meta['stem']}\n"
                )
                if chunk_idx > 0:
                    prev_indices = self._chunk_image_indices(chunk_idx - 1)
                    prev_set = set(prev_indices)
                    shared_indices = [idx for idx in image_indices if idx in prev_set]
                    overlap_ok = len(shared_indices) == self.overlap
                    first_overlap = self.img_meta[shared_indices[0]]
                    last_overlap = self.img_meta[shared_indices[-1]]
                    f.write(
                        f"  overlap_with_prev: {overlap_ok} "
                        f"image_indices={shared_indices} "
                        f"time_idx=[{first_overlap['time_idx']},{last_overlap['time_idx']}] "
                        f"stem=[{first_overlap['stem']},{last_overlap['stem']}]\n"
                    )
                f.write("\n")
        print(f"Chunk manifest saved to {manifest_path}")
        self.save_multiview_frame_manifest()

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
        loop_dir = os.path.join(self.output_dir, "_tmp_loop_images")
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

    def _build_overlap_alignment_inputs(self, chunk_data1, chunk_data2, chunk_idx):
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

        local1, local2 = self._overlap_local_indices(chunk_idx)
        point_map1 = chunk_data1['world_points'][local1]
        point_map2 = chunk_data2['world_points'][local2]
        conf1 = chunk_data1['world_points_conf'][local1]
        conf2 = chunk_data2['world_points_conf'][local2]

        mask = None
        if chunk_data1["mask"] is not None:
            mask1 = chunk_data1["mask"][local1]
            mask2 = chunk_data2["mask"][local2]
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
        return self._build_depth_constraints_at_indices(chunk_data, list(range(begin, end)))

    def _build_depth_constraints_at_indices(self, chunk_data, indices):
        sim3_constraint, constraint_weights = get_sim3_constraint_config(self.config)
        depth_constraint_config = sim3_constraint.get("deep", {})
        if constraint_weights["deep"] <= 0.0:
            return None, None
        required_keys = ("depth", "extrinsic", "intrinsic")
        if any(key not in chunk_data or chunk_data[key] is None for key in required_keys):
            return None, None

        depth = np.asarray(chunk_data["depth"])[indices]
        depth_points = self._unproject_depth_to_world_points(
            depth,
            np.asarray(chunk_data["extrinsic"])[indices],
            np.asarray(chunk_data["intrinsic"])[indices],
        )

        depth_conf = chunk_data.get("depth_conf")
        if depth_conf is None:
            depth_conf = np.ones(depth_points.shape[:-1], dtype=np.float32)
        else:
            depth_conf = np.asarray(depth_conf)[indices]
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

    def _build_overlap_depth_constraints(self, chunk_data1, chunk_data2, chunk_idx):
        local1, local2 = self._overlap_local_indices(chunk_idx)
        depth_points1, depth_conf1 = self._build_depth_constraints_at_indices(chunk_data1, local1)
        depth_points2, depth_conf2 = self._build_depth_constraints_at_indices(chunk_data2, local2)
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

    def _build_overlap_pose_constraints(self, chunk_data1, chunk_data2, chunk_idx):
        _, constraint_weights = get_sim3_constraint_config(self.config)
        if constraint_weights["camera_pose"] <= 0.0:
            return None, None, None
        if "extrinsic" not in chunk_data1 or "extrinsic" not in chunk_data2:
            return None, None, None

        local1, local2 = self._overlap_local_indices(chunk_idx)
        extrinsics1 = np.asarray(chunk_data1["extrinsic"])[local1]
        extrinsics2 = np.asarray(chunk_data2["extrinsic"])[local2]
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

    def process_single_chunk(self, range_1, chunk_idx=None, range_2=None, is_loop=False):
        chunk_label = (
            f"loop_{range_1[0]}_{range_1[1]}_{range_2[0]}_{range_2[1]}"
            if is_loop else f"chunk_{chunk_idx}"
        )
        chunk_timer = time.perf_counter()
        start_idx, end_idx = range_1
        chunk_image_paths = (
            self._chunk_image_paths(chunk_idx)
            if not is_loop and range_2 is None and chunk_idx is not None
            else self.img_list[start_idx:end_idx]
        )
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
            save_dir = self.result_loop_dir
            filename = f"loop_{range_1[0]}_{range_1[1]}_{range_2[0]}_{range_2[1]}.npy"
        else:
            if chunk_idx is None:
                raise ValueError("chunk_idx must be provided when is_loop is False")
            save_dir = self.result_unaligned_dir
            filename = f"chunk_{chunk_idx}.npy"
        
        save_path = os.path.join(save_dir, filename)
                    
        if not is_loop and range_2 is None:
            extrinsics = predictions['extrinsic']
            intrinsics = predictions['intrinsic']
            frame_indices = self._chunk_image_indices(chunk_idx)
            self.all_camera_poses.append((frame_indices, extrinsics))
            self.all_camera_intrinsics.append((frame_indices, intrinsics))

        predictions['depth'] = np.squeeze(predictions['depth'])
        mask_start = time.perf_counter()
        self._apply_non_sky_confidence_mask(predictions, chunk_image_paths)
        print(f"[Timing][{chunk_label}] apply mask: {time.perf_counter() - mask_start:.3f}s")

        save_start = time.perf_counter()
        np.save(save_path, predictions)
        print(f"[Timing][{chunk_label}] save npy: {time.perf_counter() - save_start:.3f}s")
        if not is_loop and range_2 is None:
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
        chunk_image_paths = [self._chunk_image_paths(idx) for idx in chunk_indices]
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

            frame_indices = self._chunk_image_indices(chunk_idx)
            self.all_camera_poses.append((frame_indices, predictions['extrinsic']))
            self.all_camera_intrinsics.append((frame_indices, predictions['intrinsic']))

            mask_start = time.perf_counter()
            self._apply_non_sky_confidence_mask(predictions, image_paths)
            print(f"[Timing][{chunk_label}] apply mask: {time.perf_counter() - mask_start:.3f}s")

            save_start = time.perf_counter()
            save_path = os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy")
            np.save(save_path, predictions)
            print(f"[Timing][{chunk_label}] save npy: {time.perf_counter() - save_start:.3f}s")

            pcd_start = time.perf_counter()
            self.save_chunk_pointcloud(predictions, chunk_idx, self.pcd_unaligned_dir)
            print(f"[Timing][{chunk_label}] save pointcloud: {time.perf_counter() - pcd_start:.3f}s")

        print(f"[Timing][batch {chunk_indices[0]}-{chunk_indices[-1]}] total: {time.perf_counter() - batch_timer:.3f}s")

    def _apply_non_sky_confidence_mask(self, predictions, image_paths):
        conf = predictions.get("world_points_conf")
        if conf is None or len(image_paths) != conf.shape[0]:
            return

        final_hw = conf.shape[-2:]
        model_name = self.config.get("Weights", {}).get("model")
        if model_name == "VGGT-Omega":
            omega_config = self.config.get("Model", {}).get("vggt_omega", {})
            preprocess_mask = lambda mask: _preprocess_omega_boolean_mask(
                mask,
                final_hw,
                mode=omega_config.get("preprocess_mode", "balanced"),
                image_resolution=int(omega_config.get("image_resolution", 512)),
            )
            padding_masks = []
            for path in image_paths:
                with Image.open(path) as image:
                    width, height = image.size
                padding_masks.append(preprocess_mask(np.ones((height, width), dtype=bool)))
            padding_mask = np.stack(padding_masks)
        else:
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
            if model_name == "VGGT-Omega":
                sky_masks = []
                for image_path in image_paths:
                    sky_mask = _load_or_create_sky_mask(image_path, self.skyseg_session)
                    sky_masks.append(
                        np.ones(final_hw, dtype=bool)
                        if sky_mask is None else preprocess_mask(sky_mask > 0)
                    )
            else:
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
    
    def process_long_sequence(self):
        if self.overlap >= self.chunk_size:
            raise ValueError(f"[SETTING ERROR] Overlap ({self.overlap}) must be less than chunk size ({self.chunk_size})")
        num_cameras = len(self.active_camera_order) if self.is_multiview else 1
        if self.chunk_size % num_cameras or self.overlap % num_cameras:
            raise ValueError("chunk_size and overlap must contain complete synchronized timestamps")
        timestep_chunks = build_timestep_chunks(
            total=len(self.img_list) // num_cameras,
            size=self.chunk_size // num_cameras,
            overlap=self.overlap // num_cameras,
            mode=self.overlap_mode,
            dilation=self.non_continuous_dilation,
        )
        self.chunk_frame_indices = [
            [time_idx * num_cameras + camera_idx for time_idx in chunk for camera_idx in range(num_cameras)]
            for chunk in timestep_chunks
        ]
        self.chunk_indices = [
            (indices[0], indices[-1] + 1) for indices in self.chunk_frame_indices
        ]
        num_chunks = len(self.chunk_indices)
        self.save_chunk_manifest()

        for batch_start in range(0, len(self.chunk_indices), self.chunk_batch_size):
            batch_indices = list(range(batch_start, min(batch_start + self.chunk_batch_size, len(self.chunk_indices))))
            print(f'[Progress]: {batch_indices[0]}-{batch_indices[-1]}/{len(self.chunk_indices)-1}')
            self.process_chunk_batch(batch_indices)
            torch.cuda.empty_cache()


        if self.loop_enable:
            print('Loop SIM(3) estimating...')
            loop_results = process_loop_list(self.chunk_indices,
                                             self.loop_list,
                                             half_window = int(self.config['Model']['loop_chunk_size'] / 2))
            loop_results = remove_duplicates(loop_results)
            print(loop_results)
            # return e.g. (31, (1574, 1594), 2, (129, 149))
            for item in loop_results:
                single_chunk_predictions = self.process_single_chunk(item[1], range_2=item[3], is_loop=True)

                self.loop_predict_list.append((item, single_chunk_predictions))
                print(item)
        print(
            f"Processing {len(self.img_list)} images in {num_chunks} chunks of size {self.chunk_size} with {self.overlap} overlap")

        del self.model # Save GPU Memory
        torch.cuda.empty_cache()

        rig_cfg = self.config.get("Model", {}).get("rig_aware", {})
        one_stage_overlap = rig_cfg.get("optimization_policy") == "overlap_one_stage"
        use_pairwise_measurements = one_stage_overlap and (
            float(rig_cfg.get("lambda_pairwise_sim3", 0.0)) > 0.0
            or bool(rig_cfg.get("overlap_use_pairwise_sim3_init", False))
        )
        if use_pairwise_measurements:
            print(
                "[RigAware one-stage] Extracting robust pairwise Sim(3) "
                "measurements for the coupled Sim(3)-body-rig objective."
            )
        elif one_stage_overlap:
            print(
                "[RigAware one-stage] Using direct overlap/rig factors without "
                "a separate pairwise Sim(3) measurement."
            )

        # import pdb; pdb.set_trace()
        print("Aligning all the chunks...")
        for chunk_idx in range(len(self.chunk_indices)-1):

            if one_stage_overlap and not use_pairwise_measurements:
                self.sim3_list.append(
                    (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
                )
                continue

            print(f"Aligning {chunk_idx} and {chunk_idx+1} (Total {len(self.chunk_indices)-1})")
            chunk_data1 = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy"), allow_pickle=True).item()
            chunk_data2 = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx+1}.npy"), allow_pickle=True).item()
            point_map1, point_map2, conf1, conf2, mask = self._build_overlap_alignment_inputs(
                chunk_data1,
                chunk_data2,
                chunk_idx,
            )
            pose_points1, pose_points2, pose_point_weights = self._build_overlap_pose_constraints(
                chunk_data1,
                chunk_data2,
                chunk_idx,
            )
            depth_points1, depth_conf1, depth_points2, depth_conf2 = self._build_overlap_depth_constraints(
                chunk_data1,
                chunk_data2,
                chunk_idx,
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


        if self.loop_enable and not one_stage_overlap:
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


        if self.loop_enable and not one_stage_overlap:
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
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        if self.loop_enable and not one_stage_overlap and bool(
            self.config.get("Model", {}).get("rig_aware", {}).get("enable", False)
        ):
            print(
                f"[RigAware] Starting from loop-optimized Sim3 and passing "
                f"{len(self.loop_sim3_list)} detected loop edges to the joint optimizer."
            )

        sim3_only_transforms = [
            (float(scale), np.asarray(rotation).copy(), np.asarray(translation).copy())
            for scale, rotation, translation in accumulate_sim3_transforms(self.sim3_list)
        ]
        rig_aware_result = optimize_rig_aware_from_runner(self, self.sim3_list)

        print('Apply alignment')
        if rig_aware_result is not None:
            self.sim3_list = rig_aware_result["absolute_sim3"][1:]
        else:
            self.sim3_list = accumulate_sim3_transforms(self.sim3_list)

        # A one-stage solve has no independent Sim(3) result: Sim(3), body
        # poses and rig extrinsics are variables of the same objective. Do not
        # export an identity/pre-joint snapshot that looks like another stage.
        if not one_stage_overlap:
            self.materialize_alignment_variant(
                os.path.join("_alignment_variants", "sim3"),
                sim3_only_transforms,
            )

        chunk_data_first = np.load(os.path.join(self.result_unaligned_dir, "chunk_0.npy"),
                                      allow_pickle=True).item()
        np.save(os.path.join(self.result_aligned_dir, "chunk_0.npy"), chunk_data_first)

        for chunk_idx in range(len(self.chunk_indices) - 1):
            print(f'Applying {chunk_idx + 1} -> {chunk_idx} (Total {len(self.chunk_indices) - 1})')
            s, R, t = self.sim3_list[chunk_idx]

            chunk_data = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx + 1}.npy"),
                                     allow_pickle=True).item()

            chunk_data['world_points'] = apply_sim3_direct(chunk_data['world_points'], s, R, t)

            aligned_path = os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx + 1}.npy")
            np.save(aligned_path, chunk_data)

        if rig_aware_result is not None:
            all_poses, all_intrinsics, traj_camera = self.build_rig_aware_camera_poses(
                rig_aware_result
            )
        else:
            all_poses, all_intrinsics, traj_camera = self.build_aligned_camera_poses()
        if rig_aware_result is not None:
            self.save_pose_consistent_pointclouds(rig_aware_result, all_poses)
        else:
            self.save_aligned_pointclouds()
        self.save_camera_poses(all_poses, all_intrinsics, traj_camera)
        
        print('Done.')

    def run(self):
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

        self.process_long_sequence()

    def build_aligned_camera_poses(self, sim3_transforms=None):
        if sim3_transforms is None:
            sim3_transforms = self.sim3_list
        all_poses = [None] * len(self.img_list)
        all_intrinsics = [None] * len(self.img_list)

        first_chunk_indices, first_chunk_extrinsics = self.all_camera_poses[0]
        _, first_chunk_intrinsics = self.all_camera_intrinsics[0]
        for i, idx in enumerate(first_chunk_indices):
            c2w = first_chunk_extrinsics[i]
            all_poses[idx] = c2w
            if first_chunk_intrinsics is not None:
                all_intrinsics[idx] = first_chunk_intrinsics[i]

        for chunk_idx in range(1, len(self.all_camera_poses)):
            chunk_indices, chunk_extrinsics = self.all_camera_poses[chunk_idx]
            _, chunk_intrinsics = self.all_camera_intrinsics[chunk_idx]
            s, R, t = sim3_transforms[
                chunk_idx - 1]  # When call self.save_camera_poses(), all the sim3 are aligned to the first chunk.

            S = np.eye(4)
            S[:3, :3] = s * R
            S[:3, 3] = t

            for i, idx in enumerate(chunk_indices):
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

    def build_rig_aware_camera_poses(self, rig_aware_result):
        """Materialize the optimized per-timestep rig trajectory.

        The joint optimizer estimates one body pose per global timestep and one
        body-to-camera extrinsic per camera.  Using only its chunk Sim(3) output
        would discard the trajectory variables optimized by the motion and rig
        losses.
        """
        data = rig_aware_result["data"]
        export = rig_aware_result["export"]
        time_to_idx = {
            time_value.item() if hasattr(time_value, "item") else time_value: idx
            for idx, time_value in enumerate(data.time_values)
        }
        camera_to_idx = {
            _camera_key(camera): idx for idx, camera in enumerate(data.camera_order)
        }

        body_rotation = np.asarray(export["body_rotation"])
        body_center = np.asarray(export["body_center"])
        extrinsic_rotation = np.asarray(export["extrinsic_rotation"])
        extrinsic_translation = np.asarray(export["extrinsic_translation"])
        optimized_intrinsics = np.asarray(export["intrinsics"])

        all_poses = [None] * len(self.img_list)
        all_intrinsics = [None] * len(self.img_list)
        for global_idx, meta in enumerate(self.img_meta):
            time_value = meta["time_idx"]
            time_idx = time_to_idx.get(time_value)
            camera_idx = camera_to_idx.get(_camera_key(meta["camera"]))
            if time_idx is None or camera_idx is None:
                raise ValueError(
                    f"[RigAware] cannot map frame {global_idx}: "
                    f"time={time_value!r}, camera={meta['camera']!r}"
                )

            rb = body_rotation[time_idx]
            cb = body_center[time_idx]
            re = extrinsic_rotation[camera_idx]
            te = extrinsic_translation[camera_idx]
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = rb @ re
            pose[:3, 3] = cb + rb @ te
            all_poses[global_idx] = pose

            log_fx, log_fy, cx, cy = optimized_intrinsics[camera_idx]
            intrinsic = np.eye(3, dtype=np.float64)
            intrinsic[0, 0] = np.exp(log_fx)
            intrinsic[1, 1] = np.exp(log_fy)
            intrinsic[0, 2] = cx
            intrinsic[1, 2] = cy
            all_intrinsics[global_idx] = intrinsic

        traj_camera = self._resolve_active_camera(self.traj_camera)
        if traj_camera is None:
            raise ValueError(
                f"[MULTIVIEW ERROR] trajectory camera '{self.traj_camera}' was not found in "
                f"{self.active_camera_order}"
            )
        print(
            f"[RigAware] materialized optimized body trajectory for "
            f"{len(data.time_values)} timesteps and {len(data.camera_order)} cameras"
        )
        return all_poses, all_intrinsics, traj_camera

    def materialize_alignment_variant(self, variant_name, sim3_transforms):
        """Save a complete reconstruction variant while raw chunk outputs still exist."""
        variant_dir = os.path.join(self.output_dir, variant_name)
        variant_pcd_dir = os.path.join(variant_dir, "pcd")
        os.makedirs(variant_pcd_dir, exist_ok=True)

        for chunk_idx in range(len(self.chunk_indices)):
            chunk_data = np.load(
                os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy"),
                allow_pickle=True,
            ).item()
            if chunk_idx > 0:
                scale, rotation, translation = sim3_transforms[chunk_idx - 1]
                chunk_data["world_points"] = apply_sim3_direct(
                    chunk_data["world_points"], scale, rotation, translation
                )
            self.save_chunk_pointcloud(chunk_data, chunk_idx, variant_pcd_dir)

        combined_path = os.path.join(variant_pcd_dir, "combined_pcd.ply")
        if os.path.exists(combined_path):
            os.remove(combined_path)
        merge_ply_files(variant_pcd_dir, combined_path)
        for chunk_idx in range(len(self.chunk_indices)):
            chunk_path = os.path.join(variant_pcd_dir, f"{chunk_idx}_pcd.ply")
            if os.path.exists(chunk_path):
                os.remove(chunk_path)

        all_poses, all_intrinsics, traj_camera = self.build_aligned_camera_poses(
            sim3_transforms=sim3_transforms
        )
        self.save_camera_poses(
            all_poses,
            all_intrinsics,
            traj_camera,
            output_dir=variant_dir,
        )
        print(f"Saved alignment variant '{variant_name}' to {variant_dir}")

    def save_aligned_pointclouds(self):
        for chunk_idx in range(len(self.chunk_indices)):
            chunk_data = np.load(
                os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx}.npy"),
                allow_pickle=True,
            ).item()
            self.save_chunk_pointcloud(chunk_data, chunk_idx, self.pcd_dir)

    def save_pose_consistent_pointclouds(self, rig_aware_result, all_poses):
        """Re-fuse every raw point map with its optimized camera pose and scale."""
        export = rig_aware_result["export"]
        chunk_scales = np.asarray(export["chunk_scale"])
        chunk_rotations = np.asarray(export["chunk_rotation"])
        chunk_translations = np.asarray(export["chunk_translation"])
        model_config = self.config.get("Model", {})
        pose_mode = model_config.get("rig_aware", {}).get(
            "refusion_pose_mode",
            model_config.get("Pointcloud_Save", {}).get(
                "refusion_pose_mode", "camera_pose"
            ),
        )
        if pose_mode not in ("camera_pose", "chunk_sim3"):
            raise ValueError(f"unsupported rig_aware.refusion_pose_mode: {pose_mode}")
        print(f"[RigAware] point-cloud re-fusion mode: {pose_mode}")
        for chunk_idx in range(len(self.chunk_indices)):
            chunk_data = np.load(
                os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy"),
                allow_pickle=True,
            ).item()
            points = np.asarray(chunk_data["world_points"]).copy()
            old_poses = np.asarray(chunk_data["extrinsic"])
            frame_indices = self._chunk_image_indices(chunk_idx)
            if len(points) != len(frame_indices) or len(old_poses) != len(frame_indices):
                raise ValueError(
                    f"chunk {chunk_idx}: pose-consistent re-fusion expected "
                    f"{len(frame_indices)} frames, got points={len(points)} "
                    f"poses={len(old_poses)}"
                )
            scale = float(chunk_scales[chunk_idx])
            if pose_mode == "chunk_sim3":
                # Raw point maps already share the chunk coordinate system
                # optimized by the overlap objective. Apply that optimized
                # Sim(3) directly instead of independently warping each frame.
                points = (
                    scale
                    * np.einsum(
                        "ij,...j->...i", chunk_rotations[chunk_idx], points
                    )
                    + chunk_translations[chunk_idx]
                )
            else:
                for local_idx, global_idx in enumerate(frame_indices):
                    points[local_idx] = transform_frame_points(
                        points[local_idx],
                        old_poses[local_idx],
                        all_poses[global_idx],
                        scale,
                    )
            chunk_data["world_points"] = points
            self.save_chunk_pointcloud(chunk_data, chunk_idx, self.pcd_dir)
        print("[RigAware] saved pose-consistent scaled point-cloud re-fusion")

    def save_camera_poses(self, all_poses, all_intrinsics, traj_camera, output_dir=None):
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

        output_dir = self.output_dir if output_dir is None else output_dir
        os.makedirs(output_dir, exist_ok=True)
        all_poses_path = os.path.join(output_dir, 'camera_poses_all_views.txt')
        with open(all_poses_path, 'w') as f:
            for pose in all_poses:
                flat_pose = pose.flatten()
                f.write(' '.join([str(x) for x in flat_pose]) + '\n')
        print(f"All camera poses saved to {all_poses_path}")

        if all_intrinsics[0] is not None:
            all_intrinsics_path = os.path.join(output_dir, 'intrinsic_all_views.txt')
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

        poses_path = os.path.join(output_dir, 'camera_poses.txt')
        with open(poses_path, 'w') as f:
            for pose in traj_poses:
                flat_pose = pose.flatten()
                f.write(' '.join([str(x) for x in flat_pose]) + '\n')
        print(f"Trajectory poses for camera '{traj_camera}' saved to {poses_path}")

        if traj_intrinsics and traj_intrinsics[0] is not None:
            intrinsics_path = os.path.join(output_dir, 'intrinsic.txt')
            with open(intrinsics_path, 'w') as f:
                for intrinsic in traj_intrinsics:
                    fx = intrinsic[0, 0]
                    fy = intrinsic[1, 1]
                    cx = intrinsic[0, 2]
                    cy = intrinsic[1, 2]
                    f.write(f'{fx} {fy} {cx} {cy}\n')
            print(f"Trajectory intrinsics for camera '{traj_camera}' saved to {intrinsics_path}")

        ply_path = os.path.join(output_dir, 'camera_poses.ply')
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
    parser.add_argument('--chunk_batch_size', type=int, required=False, default=None,
                        help='Number of regular chunks to infer in one backbone batch. Overrides Model.chunk_batch_size.')
    parser.add_argument('--disable_sky_mask', action='store_true',
                        help='Disable non-sky masking. By default, sky mask is applied like TALO.')
    args = parser.parse_args()

    config = load_config(args.config)
    model_config = config.get('Model', {})
    if args.chunk_batch_size is not None:
        if args.chunk_batch_size < 1:
            parser.error('--chunk_batch_size must be at least 1')
        model_config['chunk_batch_size'] = args.chunk_batch_size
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

    vggt_long = VGGT_Long(
        image_dir,
        save_dir,
        config,
        camera_order=camera_order,
        loop_camera=loop_camera,
        traj_camera=traj_camera,
        use_sky_mask=not disable_sky_mask,
    )
    vggt_long.run()
    vggt_long.close()

    del vggt_long
    torch.cuda.empty_cache()
    gc.collect()

    all_ply_path = os.path.join(save_dir, f'pcd/combined_pcd.ply')
    input_dir = os.path.join(save_dir, f'pcd')
    print("Saving all the point clouds")
    merge_ply_files(input_dir, all_ply_path)
    print('All done.')
    sys.exit()
