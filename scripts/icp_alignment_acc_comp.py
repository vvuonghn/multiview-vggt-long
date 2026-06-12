#!/usr/bin/env python3

import numpy as np
import open3d as o3d
import argparse
import os
import time
from typing import Dict, Any, Tuple, Optional

def load_gt_poses(npz_path: str) -> np.ndarray:

    # 读 Waymo 的 W2C 但是我们需要转化为 C2W

    data = np.load(npz_path)
    R = data['R']  # (N, 3, 3) - W2C旋转矩阵
    T = data['T']  # (N, 3) - 相机在世界坐标系中的位置
    
    N = len(R)
    poses = np.zeros((N, 4, 4))
    
    for i in range(N):
        # Waymo数据集提供的是W2C格式
        # 需要转换为C2W格式以匹配预测位姿
        
        R_w2c = R[i]
        t_w2c = T[i]
        
        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c
        
        poses[i, :3, :3] = R_c2w
        poses[i, :3, 3] = t_c2w
        poses[i, 3, 3] = 1.0
    
    # 返回需要的 C2W 形式
    return poses

def load_predicted_poses(txt_path: str) -> np.ndarray:

    poses = []
    
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                values = list(map(float, line.split()))
                if len(values) == 16:
                    pose = np.array(values).reshape(4, 4)
                    poses.append(pose)
    
    return np.array(poses)

def load_poses_qxyz(pose_file, inv = False):

    poses = []
    idx_list = []

    with open(pose_file, 'r') as f:
        lines = f.readlines()

        for line in lines:
            # 跳过注释行
            if line.startswith('#'):
                continue

            data = list(map(float, line.split()))

            idx, tx, ty, tz, qx, qy, qz, qw = data
            idx_list.append(int(idx))

            T_w_cam0 = np.array([
                [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw), tx],
                [2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw), ty],
                [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2), tz],
                [0, 0, 0, 1]
            ])
            if inv:
                T_w_cam0 = np.linalg.inv(T_w_cam0)
            poses.append(T_w_cam0)

    return np.array(poses), idx_list

def save_dict_to_txt(dictionary, file_path):

    with open(file_path, 'w', encoding='utf-8') as file:
        for key, value in dictionary.items():
            file.write(f"{key}: {value}\n")  # 写入 key: value 并换行

    print(f"字典已保存至 {file_path}")

def compute_sim3_transformation(poses_pred: np.ndarray, poses_gt: np.ndarray) -> Tuple[np.ndarray, float]:
    """
        计算 SIM3， 预测位姿对齐到 GT 位姿，Umeyama 算法
    """

    pred_xyz = poses_pred[:, :3, 3]  # (N, 3)
    gt_xyz = poses_gt[:, :3, 3]     # (N, 3)

    pred_mean = np.mean(pred_xyz, axis=0)
    gt_mean = np.mean(gt_xyz, axis=0)
    pred_centered = pred_xyz - pred_mean
    gt_centered = gt_xyz - gt_mean

    S = np.sum(np.linalg.norm(gt_centered, axis=1) / np.sum(np.linalg.norm(pred_centered, axis=1)))
    
    H = pred_centered.T @ gt_centered  # (3, 3)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # 确保 det(R) = 1
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = gt_mean - S * (R @ pred_mean)

    sim3_matrix = np.eye(4)
    sim3_matrix[:3, :3] = S * R 
    sim3_matrix[:3, 3] = t

    return sim3_matrix, S

## ======= ##

def evaluate_pointclouds(pred_aligned: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:

    print("计算点云距离...")
    
    # 使用 open3d 计算最近距离，避免自定义距离计算导致内存问题
    pred_pcd = o3d.geometry.PointCloud()
    pred_pcd.points = o3d.utility.Vector3dVector(pred_aligned)
    
    gt_pcd = o3d.geometry.PointCloud()
    gt_pcd.points = o3d.utility.Vector3dVector(gt)
    
    # open3d
    min_distances_pred_to_gt = np.asarray(pred_pcd.compute_point_cloud_distance(gt_pcd))
    min_distances_gt_to_pred = np.asarray(gt_pcd.compute_point_cloud_distance(pred_pcd))
    
    paper_metrics = compute_paper_metrics(min_distances_pred_to_gt, min_distances_gt_to_pred)
    results = paper_metrics
    
    return results

def compute_paper_metrics(distances_pred_to_gt: np.ndarray, 
                         distances_gt_to_pred: np.ndarray) -> Dict[str, float]:
    """
        distances_pred_to_gt: 预测点到GT的距离
        distances_gt_to_pred: GT点到预测的距离
    """
    # RMSE for Accuracy 预测点到GT的RMSE
    rmse_accuracy = np.sqrt(np.mean(distances_pred_to_gt ** 2))
    
    # RMSE for Completion GT点到预测的RMSE
    rmse_completion = np.sqrt(np.mean(distances_gt_to_pred ** 2))
    
    # Chamfer Distance 两个RMSE的平均值
    chamfer_distance = (rmse_accuracy + rmse_completion) / 2
    
    # 平均 Chamfer Distance 使用平均距离而非RMSE，只是算一下但是不用这个，用上面那个
    mean_chamfer_distance = (np.mean(distances_pred_to_gt) + np.mean(distances_gt_to_pred)) / 2
    
    return {
        'rmse_accuracy': rmse_accuracy,
        'rmse_completion': rmse_completion, 
        'chamfer_distance': chamfer_distance,
        'mean_chamfer_distance': mean_chamfer_distance
    }


## ======= ##

def load_pointcloud(file_path: str) -> o3d.geometry.PointCloud:

    print(f"加载点云: {file_path}")
    pcd = o3d.io.read_point_cloud(file_path)
    
    if len(pcd.points) == 0:
        raise ValueError(f"无法加载点云文件: {file_path}")
    
    print(f"点云点数: {len(pcd.points)}")
    return pcd

def preprocess_pointcloud(pcd: o3d.geometry.PointCloud, 
                         voxel_size: float = 0.1,
                         remove_outliers: bool = True) -> o3d.geometry.PointCloud:
    print(f"预处理点云，体素大小: {voxel_size}")
    
    pcd_down = pcd.voxel_down_sample(voxel_size)
    print(f"下采样后点数: {len(pcd_down.points)}")
    
    if remove_outliers:
        pcd_down, _ = pcd_down.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        print(f"去除离群点后点数: {len(pcd_down.points)}")
    
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 2, max_nn=30
        )
    )
    
    return pcd_down

def load_camera_poses(pose_file: str) -> np.ndarray:
    poses = []
    
    with open(pose_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                values = list(map(float, line.split()))
                if len(values) == 16:
                    pose = np.array(values).reshape(4, 4)
                    poses.append(pose)
    
    return np.array(poses)

def compute_pose_based_scale_alignment(source_poses: np.ndarray, target_poses: np.ndarray) -> Tuple[float, np.ndarray]:

    print("\n=== 基于相机位姿的尺度对齐 ===")
    
    N = min(len(source_poses), len(target_poses))
    print(f"使用位姿数量: {N}")
    
    positions_source = source_poses[:N, :3, 3]  # (N, 3)
    positions_target = target_poses[:N, :3, 3]   # (N, 3)
    
    centroid_source = np.mean(positions_source, axis=0)
    centroid_target = np.mean(positions_target, axis=0)
    
    print(f"源位置质心: {centroid_source}")
    print(f"目标位置质心: {centroid_target}")
    
    positions_source_centered = positions_source - centroid_source
    positions_target_centered = positions_target - centroid_target
    
    scale_source = np.sqrt(np.sum(positions_source_centered ** 2))
    scale_target = np.sqrt(np.sum(positions_target_centered ** 2))
    scale_factor = scale_target / scale_source if scale_source > 1e-8 else 1.0
    
    print(f"尺度因子: {scale_factor:.6f}")
    print(f"源位置范围: {scale_source:.6f}")
    print(f"目标位置范围: {scale_target:.6f}")
    
    positions_source_scaled = positions_source_centered * scale_factor
    
    # 使用Kabsch算法计算旋转矩阵
    H = positions_source_scaled.T @ positions_target_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    # 确保是右手坐标系
    if np.linalg.det(R) < 0:
        print("检测到反射，修正为右手坐标系")
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    aligned_source = (positions_source_scaled @ R.T) + centroid_target
    alignment_error = np.mean(np.linalg.norm(aligned_source - positions_target, axis=1))
    print(f"位姿对齐误差: {alignment_error:.6f}")
    
    return scale_factor, R

def estimate_scale_factor_from_poses(source_pose_file: str, target_pose_file: str) -> Tuple[float, np.ndarray]:

    print("\n=== 从相机位姿估计尺度因子 ===")
    
    # 加载位姿文件
    source_poses = load_camera_poses(source_pose_file)
    target_poses = load_camera_poses(target_pose_file)
    
    print(f"源位姿数量: {len(source_poses)}")
    print(f"目标位姿数量: {len(target_poses)}")
    
    # 计算尺度对齐
    scale_factor, rotation_matrix = compute_pose_based_scale_alignment(source_poses, target_poses)
    print(scale_factor)
    return scale_factor, rotation_matrix
        

def run_icp_alignment(source_pcd: o3d.geometry.PointCloud,
                     target_pcd: o3d.geometry.PointCloud,
                     max_correspondence_distance: float = 0.1,
                     init_transform: np.ndarray = None) -> Tuple[np.ndarray, Dict[str, Any]]:

    print("\n=== 开始ICP对齐 ===")
    
    if init_transform is None:
        init_transform = np.eye(4)
    
    estimation_method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    method_name = "Point-to-Point ICP"
    
    print(f"使用方法: {method_name}")
    print(f"最大对应距离: {max_correspondence_distance}")
    
    # 运行ICP
    start_time = time.time()
    
    reg_result = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_pcd,
        max_correspondence_distance=max_correspondence_distance,
        init=init_transform,
        estimation_method=estimation_method,
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=100
        )
    )
    
    alignment_time = time.time() - start_time
    
    print(f"\nICP配准完成，耗时: {alignment_time:.2f}秒")
    print(f"适应度 (Fitness): {reg_result.fitness:.6f}")
    print(f"内点RMSE: {reg_result.inlier_rmse:.6f}")
    print(f"对应点数: {len(reg_result.correspondence_set)}")
    
    # open3d 对齐的结果信息
    result_info = {
        'fitness': reg_result.fitness,
        'inlier_rmse': reg_result.inlier_rmse,
        'correspondence_count': len(reg_result.correspondence_set),
        'alignment_time': alignment_time,
        'method': method_name,
        'max_correspondence_distance': max_correspondence_distance
    }
    
    return reg_result.transformation, result_info

def evaluate_alignment(source_pcd: o3d.geometry.PointCloud,
                      target_pcd: o3d.geometry.PointCloud) -> Dict[str, Any]:

    print("\n=== 评估对齐结果 ===")
    
    # 计算距离
    distances = np.asarray(source_pcd.compute_point_cloud_distance(target_pcd))
    
    # 统计信息
    mean_distance = np.mean(distances)
    median_distance = np.median(distances)
    std_distance = np.std(distances)
    max_distance = np.max(distances)
    min_distance = np.min(distances)
    rmse = np.sqrt(np.mean(distances ** 2))
    
    # 不同距离下内点比例检查对齐质量
    thresholds = [0.1, 0.2, 0.5, 1.0, 2.0]
    inlier_ratios = {}
    for thresh in thresholds:
        inlier_ratio = np.sum(distances < thresh) / len(distances)
        inlier_ratios[f'inlier_ratio_{thresh}m'] = inlier_ratio
    
    print(f"平均距离: {mean_distance:.6f}")
    print(f"中位数距离: {median_distance:.6f}")
    print(f"标准差: {std_distance:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"最大距离: {max_distance:.6f}")
    print(f"最小距离: {min_distance:.6f}")
    
    print("\n不同阈值下的内点比例:")
    for thresh in thresholds:
        ratio = inlier_ratios[f'inlier_ratio_{thresh}m']
        print(f"  {thresh}m: {ratio:.3f} ({ratio*100:.1f}%)")
    
    # 对齐结果字典
    results = {
        'mean_distance': mean_distance,
        'median_distance': median_distance,
        'std_distance': std_distance,
        'rmse': rmse,
        'max_distance': max_distance,
        'min_distance': min_distance,
        'distances': distances,
        **inlier_ratios
    }
    
    return results


def generate_output_path(source_path: str) -> str:

    source_dir = os.path.dirname(source_path)
    
    folder_name = source_dir.replace('/', '_').replace('\\', '_')
    if folder_name.startswith('_'):
        folder_name = folder_name[1:]
    
    output_path = os.path.join('./results', folder_name)
    
    return output_path

def main():

    parser = argparse.ArgumentParser(description="使用open3d的ICP进行点云对齐和评估")
    parser.add_argument("--source", help="源点云文件")
    parser.add_argument("--target", help="目标点云文件")
    parser.add_argument("--output", "-o", default=None, help="输出结果目录")
    parser.add_argument("--voxel-size", type=float, default=0.005, help="预处理中的体素大小")
    parser.add_argument("--max-distance", type=float, default=100.0, help="ICP最大对应距离")
    parser.add_argument("--no-outlier-removal", action="store_true", help="禁用预处理中的离群点去除")
    parser.add_argument("--source-poses", help="源相机位姿文件路径")
    parser.add_argument("--target-poses", help="目标相机位姿文件路径")

    args = parser.parse_args()
    
    # 如果没有指定 output，则自动生成
    if args.output is None:
        args.output = generate_output_path(args.source)
        print(f"自动生成输出目录: {args.output}")
    
    os.makedirs(args.output, exist_ok=True)

    print("ICP对齐流程开始")
    print(f"源点云: {args.source}")
    print(f"目标点云: {args.target}")
    print(f"输出目录: {args.output}")

    # 加载点云
    source_pcd = load_pointcloud(args.source)
    target_pcd = load_pointcloud(args.target)

    # 位姿粗略对齐
    source_poses = load_predicted_poses(args.source_poses)
    target_poses = load_gt_poses(args.target_poses)

    sim3_matrix, S = compute_sim3_transformation(source_poses, target_poses)

    source_pcd.transform(sim3_matrix)

    # open3d 对齐前预处理点云
    source_pcd_processed = preprocess_pointcloud(
        source_pcd, 
        voxel_size=args.voxel_size, 
        remove_outliers=not args.no_outlier_removal
    )
    target_pcd_processed = preprocess_pointcloud(
        target_pcd, 
        voxel_size=args.voxel_size, 
        remove_outliers=not args.no_outlier_removal
    )

    # 运行ICP对齐，用 open3d 实现
    icp_transformation, alignment_info = run_icp_alignment(
        source_pcd_processed,
        target_pcd_processed,
        max_correspondence_distance=args.max_distance
    )

    # 应用变换
    source_aligned = source_pcd.transform(icp_transformation)

    _ = evaluate_alignment(
        source_pcd, 
        target_pcd
    )

    print("\nICP对齐完成")
    print("\n计算对齐指标")

    source_aligned_np = np.asarray(source_aligned.points)
    target_pcd_np = np.asarray(target_pcd.points)

    # 指标计算
    results = evaluate_pointclouds(source_aligned_np, target_pcd_np)
    print("\n指标计算完成")
    print(results)
    results_file = os.path.join(args.output, 'results.txt')
    save_dict_to_txt(results, results_file)

    return 0

if __name__ == '__main__':
    exit(main())

# python icp_alignment_acc_comp.py \
#     --source /home/vuongho/workplace/VGGT-Long/exps/_home_vuongho_workplace_VGGT-Long_data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_cpu_mp_image/2026-06-12-19-24-19/pcd/combined_pcd.ply \
#     --target /home/vuongho/workplace/VGGT-Long/data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_cpu_mp/points3d.ply \
#     --source-poses /home/vuongho/workplace/VGGT-Long/exps/_home_vuongho_workplace_VGGT-Long_data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_cpu_mp_image/2026-06-12-19-24-19/camera_poses.txt \
#     --target-poses /home/vuongho/workplace/VGGT-Long/data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_cpu_mp/cameras.npz \
#     --voxel-size 0.005 --max-distance 100

# {'rmse_accuracy': 0.610930312747491, 'rmse_completion': 2.390204675023317, 'chamfer_distance': 1.500567493885404, 'mean_chamfer_distance': 0.8044591485223106}


# python icp_alignment_acc_comp.py \
#     --source /home/vuongho/workplace/VGGT-Long/exps/_home_vuongho_workplace_VGGT-Long_data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_image/2026-06-12-19-58-43/pcd/combined_pcd.ply \
#     --target /home/vuongho/workplace/VGGT-Long/data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411/points3d.ply \
#     --source-poses /home/vuongho/workplace/VGGT-Long/exps/_home_vuongho_workplace_VGGT-Long_data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_image/2026-06-12-19-58-43/camera_poses.txt \
#     --target-poses /home/vuongho/workplace/VGGT-Long/data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411/cameras.npz \
#     --voxel-size 0.005 --max-distance 100

# refer: 405841035 at Acc: 0.635; Comp: 3.069 (from paper, Acc: 0.679; Comp: 3.216).
# {'rmse_accuracy': 0.6245697355663783, 'rmse_completion': 2.4142557036675383, 'chamfer_distance': 1.5194127196169582, 'mean_chamfer_distance': 0.823110473038722}


