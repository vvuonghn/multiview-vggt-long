import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate predicted point cloud against GT point cloud.")
    parser.add_argument("--pred", required=True, help="Predicted PLY point cloud.")
    parser.add_argument("--gt", required=True, help="Ground-truth PLY point cloud.")
    parser.add_argument("--out", default=None, help="Optional JSON output path.")
    parser.add_argument("--max_pred", type=int, default=300_000, help="Max predicted points for alignment/eval.")
    parser.add_argument("--max_gt", type=int, default=300_000, help="Max GT points for alignment/eval.")
    parser.add_argument("--icp_iters", type=int, default=15)
    parser.add_argument("--thresholds", default="0.05,0.10,0.20", help="Comma-separated distance thresholds in meters.")
    return parser.parse_args()


def load_points(path):
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        vertices = []
        for geometry in mesh.geometry.values():
            if hasattr(geometry, "vertices"):
                vertices.append(np.asarray(geometry.vertices))
        if not vertices:
            raise ValueError(f"No vertices found in {path}")
        points = np.concatenate(vertices, axis=0)
    elif hasattr(mesh, "vertices"):
        points = np.asarray(mesh.vertices)
    else:
        raise ValueError(f"Unsupported point cloud format: {path}")
    points = points[:, :3].astype(np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    return points


def sample_points(points, max_points, seed):
    if max_points <= 0 or len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(points), size=max_points, replace=False)
    return points[indices]


def estimate_sim3(src, dst):
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    cov = (dst_centered.T @ src_centered) / len(src)
    u, singular_values, vt = np.linalg.svd(cov)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    variance = np.sum(src_centered**2) / len(src)
    scale = float(np.sum(singular_values * sign) / max(variance, 1e-12))
    translation = dst_mean - scale * (src_mean @ rotation.T)
    return scale, rotation, translation


def apply_sim3(points, scale, rotation, translation):
    return scale * (points @ rotation.T) + translation


def initial_align(pred, gt):
    pred_mean = pred.mean(axis=0)
    gt_mean = gt.mean(axis=0)
    pred_radius = np.median(np.linalg.norm(pred - pred_mean, axis=1))
    gt_radius = np.median(np.linalg.norm(gt - gt_mean, axis=1))
    scale = float(gt_radius / max(pred_radius, 1e-12))
    rotation = np.eye(3)
    translation = gt_mean - scale * pred_mean
    return scale, rotation, translation


def compose_sim3(delta, current):
    delta_scale, delta_rotation, delta_translation = delta
    scale, rotation, translation = current
    new_scale = delta_scale * scale
    new_rotation = delta_rotation @ rotation
    new_translation = delta_scale * (translation @ delta_rotation.T) + delta_translation
    return new_scale, new_rotation, new_translation


def sim3_icp(pred, gt, iterations):
    transform = initial_align(pred, gt)
    aligned = apply_sim3(pred, *transform)
    gt_tree = cKDTree(gt)

    for _ in range(iterations):
        distances, indices = gt_tree.query(aligned, k=1, workers=-1)
        cutoff = np.percentile(distances, 90)
        keep = distances <= cutoff
        if np.count_nonzero(keep) < 10:
            break
        delta = estimate_sim3(aligned[keep], gt[indices[keep]])
        aligned = apply_sim3(aligned, *delta)
        transform = compose_sim3(delta, transform)

    return aligned, transform


def summarize_distances(distances, thresholds):
    summary = {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "rmse": float(np.sqrt(np.mean(distances**2))),
        "p90": float(np.percentile(distances, 90)),
        "p95": float(np.percentile(distances, 95)),
    }
    for threshold in thresholds:
        summary[f"ratio_below_{threshold:.3f}m"] = float(np.mean(distances < threshold))
    return summary


def main():
    args = parse_args()
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    pred = sample_points(load_points(args.pred), args.max_pred, seed=1)
    gt = sample_points(load_points(args.gt), args.max_gt, seed=2)
    print(f"Pred points: {len(pred)}")
    print(f"GT points: {len(gt)}")

    pred_aligned, transform = sim3_icp(pred, gt, args.icp_iters)
    gt_tree = cKDTree(gt)
    pred_tree = cKDTree(pred_aligned)
    accuracy_distances, _ = gt_tree.query(pred_aligned, k=1, workers=-1)
    completeness_distances, _ = pred_tree.query(gt, k=1, workers=-1)

    result = {
        "pred": args.pred,
        "gt": args.gt,
        "alignment": {
            "scale": transform[0],
            "rotation": transform[1].tolist(),
            "translation": transform[2].tolist(),
            "method": "Sim3 ICP, nearest-neighbor correspondences, 90th percentile trimming",
        },
        "accuracy_pred_to_gt": summarize_distances(accuracy_distances, thresholds),
        "completeness_gt_to_pred": summarize_distances(completeness_distances, thresholds),
    }

    print(json.dumps(result, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()
