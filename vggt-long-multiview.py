import numpy as np
import argparse

import os
import glob
import shutil
import threading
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

from LoopModels.LoopModel import LoopDetector
from LoopModelDBoW.retrieval.retrieval_dbow import RetrievalDBOW

from base_models.base_model import VGGTAdapter,Pi3Adapter,MapAnythingAdapter

import numpy as np

from loop_utils.sim3loop import Sim3LoopOptimizer
from loop_utils.sim3utils import *
from datetime import datetime

from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

from loop_utils.config_utils import load_config
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
DEFAULT_CAMERA_ORDER = ("FRONT_LEFT", "FRONT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")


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
    def __init__(self, image_dir, save_dir, config, camera_order=None, loop_camera="FRONT", traj_camera="FRONT"):
        self.config = config

        self.chunk_size = self.config['Model']['chunk_size']
        self.overlap = self.config['Model']['overlap']
        self.seed = 42
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.sky_mask = False
        self.useDBoW = self.config['Model']['useDBoW']

        self.img_dir = image_dir
        self.img_list = None
        self.img_meta = []
        self.is_multiview = False
        self.active_camera_order = []
        self.camera_order = _parse_camera_order(camera_order)
        self.loop_camera = loop_camera
        self.traj_camera = traj_camera
        self.loop_index_to_global = []
        self.loop_detection_dir = None
        self.output_dir = save_dir

        self.result_unaligned_dir = os.path.join(save_dir, '_tmp_results_unaligned')
        self.result_aligned_dir = os.path.join(save_dir, '_tmp_results_aligned')
        self.result_loop_dir = os.path.join(save_dir, '_tmp_results_loop')
        self.pcd_dir = os.path.join(save_dir, 'pcd')
        os.makedirs(self.result_unaligned_dir, exist_ok=True)
        os.makedirs(self.result_aligned_dir, exist_ok=True)
        os.makedirs(self.result_loop_dir, exist_ok=True)
        os.makedirs(self.pcd_dir, exist_ok=True)
        
        self.all_camera_poses = []
        self.all_camera_intrinsics = [] 
        
        self.delete_temp_files = self.config['Model']['delete_temp_files']

        if self.config['Weights']['model'] == 'VGGT':
            self.model = VGGTAdapter(self.config)
        elif self.config['Weights']['model'] == 'Pi3':
            self.model = Pi3Adapter(self.config)
        elif self.config['Weights']['model'] == 'Mapanything':
            self.model = MapAnythingAdapter(self.config)
        else:
            raise ValueError(f"Unsupported model: {self.config['Weights']['model']}. ")

        self.skyseg_session = None
        
        self.chunk_indices = None # [(begin_idx, end_idx), ...]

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

        print('init done.')

    def apply_multiview_chunk_settings(self):
        model_config = self.config.get("Model", {})
        num_cameras = len(self.active_camera_order)
        chunk_timesteps = model_config.get("chunk_timesteps")
        overlap_timesteps = model_config.get("overlap_timesteps")

        if chunk_timesteps is not None:
            self.chunk_size = int(chunk_timesteps) * num_cameras
        if overlap_timesteps is not None:
            self.overlap = int(overlap_timesteps) * num_cameras

        if self.overlap % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] overlap={self.overlap} is not divisible by "
                f"{num_cameras} cameras; chunk overlap may split a timestep."
            )
        if self.chunk_size % num_cameras != 0:
            print(
                f"[MULTIVIEW WARNING] chunk_size={self.chunk_size} is not divisible by "
                f"{num_cameras} cameras; chunks may split a timestep."
            )

        print(
            f"Multiview chunk settings: chunk_size={self.chunk_size} images "
            f"({self.chunk_size / num_cameras:g} timestamps), overlap={self.overlap} images "
            f"({self.overlap / num_cameras:g} timestamps)"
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
        if len(self.active_camera_order) != 5:
            raise ValueError(
                f"[MULTIVIEW ERROR] Expected exactly 5 cameras, got {len(self.active_camera_order)}: "
                f"{self.active_camera_order}"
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
            print(
                f"  flattened multiview overlap: {self.overlap // num_cameras} timestamps x "
                f"{num_cameras} cameras = {self.overlap} frame point maps"
            )

        point_map1 = chunk_data1['world_points'][-self.overlap:]
        point_map2 = chunk_data2['world_points'][:self.overlap]
        conf1 = chunk_data1['world_points_conf'][-self.overlap:]
        conf2 = chunk_data2['world_points_conf'][:self.overlap]

        mask = None
        if chunk_data1["mask"] is not None:
            mask1 = chunk_data1["mask"][-self.overlap:]
            mask2 = chunk_data2["mask"][:self.overlap]
            mask = mask1.squeeze() & mask2.squeeze()

        return point_map1, point_map2, conf1, conf2, mask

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
        start_idx, end_idx = range_1
        chunk_image_paths = self.img_list[start_idx:end_idx]
        if range_2 is not None:
            start_idx, end_idx = range_2
            chunk_image_paths += self.img_list[start_idx:end_idx]

        predictions = self.model.infer_chunk(chunk_image_paths)
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                predictions[key] = predictions[key].cpu().numpy().squeeze(0)
        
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
            chunk_range = self.chunk_indices[chunk_idx]
            self.all_camera_poses.append((chunk_range, extrinsics))
            self.all_camera_intrinsics.append((chunk_range, intrinsics))

        predictions['depth'] = np.squeeze(predictions['depth'])

        np.save(save_path, predictions)
        
        return predictions if is_loop or range_2 is not None else None
    
    def process_long_sequence(self):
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

        for chunk_idx in range(len(self.chunk_indices)):
            print(f'[Progress]: {chunk_idx}/{len(self.chunk_indices)-1}')
            self.process_single_chunk(self.chunk_indices[chunk_idx], chunk_idx=chunk_idx)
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

            if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                conf_threshold = min(np.median(conf1), np.median(conf2)) * 0.1
            else:
                conf_threshold = -1.0
            s, R, t = weighted_align_point_maps(point_map1, 
                                                conf1, 
                                                point_map2, 
                                                conf2,
                                                mask,
                                                conf_threshold=conf_threshold,
                                                config=self.config)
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
                    conf_threshold = min(np.median(conf_a), np.median(conf_loop)) * 0.1
                else:
                    conf_threshold = -1.0
                mask = None
                if item[1]['mask'] is not None:
                    mask_loop = item[1]['mask'][:chunk_a_range[1] - chunk_a_range[0]]
                    mask_a = chunk_data_a['mask'][chunk_a_rela_begin:chunk_a_rela_end]
                    mask = mask_loop.squeeze() & mask_a.squeeze()
                s_a, R_a, t_a = weighted_align_point_maps(point_map_a, 
                                                          conf_a, 
                                                          point_map_loop, 
                                                          conf_loop,
                                                          mask,
                                                          conf_threshold=conf_threshold,
                                                          config=self.config)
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
                    conf_threshold = min(np.median(conf_b), np.median(conf_loop)) * 0.1
                else:
                    conf_threshold = -1.0
                mask = None
                if item[1]['mask'] is not None:
                    mask_loop = item[1]['mask'][-chunk_b_range[1] + chunk_b_range[0]:]
                    mask_b = chunk_data_b['mask'][chunk_b_rela_begin:chunk_b_rela_end]
                    mask = mask_loop.squeeze() & mask_b.squeeze()
                s_b, R_b, t_b = weighted_align_point_maps(point_map_b, 
                                                          conf_b, 
                                                          point_map_loop, 
                                                          conf_loop,
                                                          mask,
                                                          conf_threshold=conf_threshold,
                                                          config=self.config)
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
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        print('Apply alignment')
        self.sim3_list = accumulate_sim3_transforms(self.sim3_list)

        def save_chunk_pointcloud(chunk_data, chunk_number):
            points = chunk_data['world_points'].reshape(-1, 3)
            colors = (chunk_data['images'].transpose(0, 2, 3, 1).reshape(-1, 3) * 255).astype(np.uint8)
            confs = chunk_data['world_points_conf'].reshape(-1)
            ply_path = os.path.join(self.pcd_dir, f'{chunk_number}_pcd.ply')
            save_confident_pointcloud_batch(
                points=points,
                colors=colors,
                confs=confs,
                output_path=ply_path,
                conf_threshold=(np.mean(confs) * self.config['Model']['Pointcloud_Save']['conf_threshold_coef']
                    if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True) else -1.0),
                sample_ratio=self.config['Model']['Pointcloud_Save']['sample_ratio']
            )

        chunk_data_first = np.load(os.path.join(self.result_unaligned_dir, "chunk_0.npy"),
                                      allow_pickle=True).item()
        np.save(os.path.join(self.result_aligned_dir, "chunk_0.npy"), chunk_data_first)
        save_chunk_pointcloud(chunk_data_first, 0)

        for chunk_idx in range(len(self.chunk_indices) - 1):
            print(f'Applying {chunk_idx + 1} -> {chunk_idx} (Total {len(self.chunk_indices) - 1})')
            s, R, t = self.sim3_list[chunk_idx]

            chunk_data = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx + 1}.npy"),
                                     allow_pickle=True).item()

            chunk_data['world_points'] = apply_sim3_direct(chunk_data['world_points'], s, R, t)

            aligned_path = os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx + 1}.npy")
            np.save(aligned_path, chunk_data)
            save_chunk_pointcloud(chunk_data, chunk_idx + 1)

        self.save_camera_poses()
        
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

    def save_camera_poses(self):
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

        all_poses_path = os.path.join(self.output_dir, 'camera_poses_all_views.txt')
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

        traj_camera = self._resolve_active_camera(self.traj_camera)
        if traj_camera is None:
            raise ValueError(
                f"[MULTIVIEW ERROR] trajectory camera '{self.traj_camera}' was not found in "
                f"{self.active_camera_order}"
            )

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

    parser = argparse.ArgumentParser(description='VGGT-Long multiview. Reconstructs 5 views and writes FRONT-only trajectory.')
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Parent image path containing 5 camera subfolders')
    parser.add_argument('--config', type=str, required=False, default='./configs/base_config.yaml',
                        help='config path')
    parser.add_argument('--camera_order', type=str, required=False,
                        default=','.join(DEFAULT_CAMERA_ORDER),
                        help='Comma-separated camera folder order for multiview input')
    parser.add_argument('--loop_camera', type=str, required=False, default='FRONT',
                        help='Camera folder name used for loop closure detection in multiview input')
    parser.add_argument('--traj_camera', type=str, required=False, default='FRONT',
                        help='Camera folder name whose poses are written to camera_poses.txt')
    args = parser.parse_args()

    config = load_config(args.config)

    image_dir = args.image_dir
    path = image_dir.split("/")
    current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    exp_dir = './exps'

    save_dir = os.path.join(
            exp_dir, image_dir.replace("/", "_"), current_datetime
        )
    
    # save_dir = os.path.join(
    #     exp_dir, path[-3] + "_" + path[-2] + "_" + path[-1], current_datetime
    # )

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
        camera_order=args.camera_order,
        loop_camera=args.loop_camera,
        traj_camera=args.traj_camera,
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
