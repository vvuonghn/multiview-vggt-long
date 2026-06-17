import argparse
import functools
import os
import tempfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import open3d as o3d
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plyfile import PlyData


DEFAULT_PRED = (
    "/home/vuongho/workplace/multiview-vggt-long/exps/"
    "data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_0.1_image_front/"
    "2026-06-12-23-37-23/pcd/combined_pcd.ply"
)
DEFAULT_GT = (
    "/home/vuongho/workplace/multiview-vggt-long/data/"
    "waymo_open_dataset_v_1_4_3/extract/"
    "segment-4058410353286511411_0.1/points3d_front.ply"
)
DEFAULT_PRED_POSES = (
    "/home/vuongho/workplace/multiview-vggt-long/exps/"
    "data_waymo_open_dataset_v_1_4_3_extract_segment-4058410353286511411_0.1_image_front/"
    "2026-06-12-23-37-23/camera_poses.txt"
)
DEFAULT_GT_POSES = (
    "/home/vuongho/workplace/multiview-vggt-long/data/"
    "waymo_open_dataset_v_1_4_3/extract/"
    "segment-4058410353286511411_1cpu/cameras.npz"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Serve a synchronized web viewer for predicted and GT point clouds."
    )
    parser.add_argument("--pred", default=DEFAULT_PRED, help="Predicted PLY point cloud.")
    parser.add_argument("--gt", default=DEFAULT_GT, help="Ground-truth PLY point cloud.")
    parser.add_argument(
        "--align",
        choices=("none", "sim3", "icp"),
        default="icp",
        help="Align pred to GT before visualization. Matches the score script flow for 'icp'.",
    )
    parser.add_argument("--pred-poses", default=DEFAULT_PRED_POSES, help="Predicted camera_poses.txt.")
    parser.add_argument("--gt-poses", default=DEFAULT_GT_POSES, help="GT cameras.npz.")
    parser.add_argument("--voxel-size", type=float, default=0.005, help="ICP preprocessing voxel size.")
    parser.add_argument("--max-distance", type=float, default=100.0, help="ICP max correspondence distance.")
    parser.add_argument(
        "--icp-max-points",
        type=int,
        default=300_000,
        help="Max raw points per cloud used to estimate ICP transform for the viewer.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=150_000,
        help="Max points to display per cloud. Use <=0 to disable sampling.",
    )
    parser.add_argument("--point-size", type=float, default=1.2, help="Point size in the web viewer.")
    parser.add_argument(
        "--color-mode",
        choices=("solid", "rgb"),
        default="solid",
        help="Use solid per-cloud colors for smoother interaction, or original per-point RGB colors.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for downsampling.")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP host.")
    parser.add_argument("--port", type=int, default=7860, help="HTTP port.")
    parser.add_argument("--no-serve", action="store_true", help="Only write the HTML file and exit.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory for generated HTML. Defaults to a temporary directory.",
    )
    return parser.parse_args()


def load_predicted_poses(txt_path):
    poses = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.strip().split()
            if len(values) == 16:
                poses.append(np.asarray(values, dtype=np.float64).reshape(4, 4))
    return np.asarray(poses)


def load_gt_poses(npz_path):
    data = np.load(npz_path)
    rotations = data["R"]
    translations = data["T"]
    poses = np.zeros((len(rotations), 4, 4), dtype=np.float64)
    for i, (rotation_w2c, translation_w2c) in enumerate(zip(rotations, translations)):
        rotation_c2w = rotation_w2c.T
        translation_c2w = -rotation_c2w @ translation_w2c
        poses[i, :3, :3] = rotation_c2w
        poses[i, :3, 3] = translation_c2w
        poses[i, 3, 3] = 1.0
    return poses


def compute_sim3_transformation(poses_pred, poses_gt):
    # Same pose-based coarse alignment used by waymo/icp_alignment_acc_comp.py.
    n = min(len(poses_pred), len(poses_gt))
    pred_xyz = poses_pred[:n, :3, 3]
    gt_xyz = poses_gt[:n, :3, 3]

    pred_mean = np.mean(pred_xyz, axis=0)
    gt_mean = np.mean(gt_xyz, axis=0)
    pred_centered = pred_xyz - pred_mean
    gt_centered = gt_xyz - gt_mean

    denom = max(np.sum(np.linalg.norm(pred_centered, axis=1)), 1e-12)
    scale = np.sum(np.linalg.norm(gt_centered, axis=1) / denom)

    h = pred_centered.T @ gt_centered
    u, _, vt = np.linalg.svd(h)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[2, :] *= -1
        rotation = vt.T @ u.T

    translation = gt_mean - scale * (rotation @ pred_mean)
    sim3 = np.eye(4, dtype=np.float64)
    sim3[:3, :3] = scale * rotation
    sim3[:3, 3] = translation
    return sim3


def apply_transform(points, transform):
    points_h = np.concatenate([points, np.ones((len(points), 1), dtype=points.dtype)], axis=1)
    return (points_h @ transform.T)[:, :3].astype(np.float32, copy=False)


def make_o3d_pointcloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64, copy=False))
    return pcd


def preprocess_for_icp(points, voxel_size):
    pcd = make_o3d_pointcloud(points)
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return pcd


def estimate_alignment(args, pred_points, gt_points):
    if args.align == "none":
        print("Alignment: none")
        return np.eye(4, dtype=np.float64)

    pred_poses_path = Path(args.pred_poses)
    gt_poses_path = Path(args.gt_poses)
    if not pred_poses_path.exists():
        raise FileNotFoundError(pred_poses_path)
    if not gt_poses_path.exists():
        raise FileNotFoundError(gt_poses_path)

    print(f"Loading pred poses: {pred_poses_path}")
    poses_pred = load_predicted_poses(pred_poses_path)
    print(f"Loading GT poses:   {gt_poses_path}")
    poses_gt = load_gt_poses(gt_poses_path)
    sim3 = compute_sim3_transformation(poses_pred, poses_gt)
    print("Alignment: pose Sim3 pred -> GT")
    print(sim3)

    if args.align == "sim3":
        return sim3

    print("Alignment: running point-to-point ICP after Sim3, same idea as score script")
    pred_for_icp, _ = sample_points(pred_points, None, args.icp_max_points, args.seed + 11)
    gt_for_icp, _ = sample_points(gt_points, None, args.icp_max_points, args.seed + 12)
    pred_sim3 = apply_transform(pred_for_icp, sim3)
    print(f"ICP raw pred points: {len(pred_for_icp):,}")
    print(f"ICP raw GT points:   {len(gt_for_icp):,}")
    pred_processed = preprocess_for_icp(pred_sim3, args.voxel_size)
    gt_processed = preprocess_for_icp(gt_for_icp, args.voxel_size)
    print(f"ICP processed pred points: {len(pred_processed.points):,}")
    print(f"ICP processed GT points:   {len(gt_processed.points):,}")
    result = o3d.pipelines.registration.registration_icp(
        pred_processed,
        gt_processed,
        args.max_distance,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=100,
        ),
    )
    print(f"ICP fitness: {result.fitness:.6f}")
    print(f"ICP inlier RMSE: {result.inlier_rmse:.6f}")
    print(result.transformation)
    return result.transformation @ sim3


def _column(vertex, name):
    if name in vertex.data.dtype.names:
        return np.asarray(vertex[name])
    return None


def load_ply(path):
    ply = PlyData.read(path)
    if "vertex" not in ply:
        raise ValueError(f"No vertex element found in {path}")

    vertex = ply["vertex"]
    names = vertex.data.dtype.names
    missing = [name for name in ("x", "y", "z") if name not in names]
    if missing:
        raise ValueError(f"Missing vertex columns {missing} in {path}")

    points = np.column_stack(
        [
            np.asarray(vertex["x"], dtype=np.float32),
            np.asarray(vertex["y"], dtype=np.float32),
            np.asarray(vertex["z"], dtype=np.float32),
        ]
    )

    red = _column(vertex, "red")
    green = _column(vertex, "green")
    blue = _column(vertex, "blue")
    colors = None
    if red is not None and green is not None and blue is not None:
        colors = np.column_stack([red, green, blue]).astype(np.uint8, copy=False)

    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if colors is not None:
        colors = colors[finite]
    return points, colors


def sample_points(points, colors, max_points, seed):
    if max_points <= 0 or len(points) <= max_points:
        return points, colors

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=max_points, replace=False)
    sampled_colors = colors[idx] if colors is not None else None
    return points[idx], sampled_colors


def center_for_view(points, center, scale):
    return (points - center) / scale


def colors_to_plotly(colors, fallback, color_mode):
    if color_mode == "solid" or colors is None:
        return fallback
    return [f"rgb({r},{g},{b})" for r, g, b in colors]


def pointcloud_trace(name, points, colors, fallback_color, point_size, color_mode):
    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="markers",
        name=name,
        marker={
            "size": point_size,
            "color": colors_to_plotly(colors, fallback_color, color_mode),
            "opacity": 0.82,
        },
    )


def make_figure(pred_points, pred_colors, gt_points, gt_colors, point_size, title, color_mode):
    all_points = np.vstack([pred_points, gt_points])
    center = np.median(all_points, axis=0)
    spread = np.percentile(np.linalg.norm(all_points - center, axis=1), 95)
    scale = float(max(spread, 1e-6))

    pred_points = center_for_view(pred_points, center, scale)
    gt_points = center_for_view(gt_points, center, scale)
    view_points = np.vstack([pred_points, gt_points])
    lower = np.percentile(view_points, 1, axis=0)
    upper = np.percentile(view_points, 99, axis=0)
    half_extent = float(max(np.max(upper - lower) / 2.0, 1e-6))
    view_center = (upper + lower) / 2.0
    axis_ranges = [
        [view_center[0] - half_extent, view_center[0] + half_extent],
        [view_center[1] - half_extent, view_center[1] + half_extent],
        [view_center[2] - half_extent, view_center[2] + half_extent],
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Predicted point cloud", "Ground truth point cloud"),
        horizontal_spacing=0.02,
    )
    fig.add_trace(
        pointcloud_trace("Pred", pred_points, pred_colors, "rgb(230,70,55)", point_size, color_mode),
        row=1,
        col=1,
    )
    fig.add_trace(
        pointcloud_trace("GT", gt_points, gt_colors, "rgb(55,135,230)", point_size, color_mode),
        row=1,
        col=2,
    )

    common_scene = {
        "aspectmode": "cube",
        "bgcolor": "white",
        "xaxis": {
            "visible": False,
            "backgroundcolor": "white",
            "gridcolor": "white",
            "zerolinecolor": "white",
            "range": axis_ranges[0],
        },
        "yaxis": {
            "visible": False,
            "backgroundcolor": "white",
            "gridcolor": "white",
            "zerolinecolor": "white",
            "range": axis_ranges[1],
        },
        "zaxis": {
            "visible": False,
            "backgroundcolor": "white",
            "gridcolor": "white",
            "zerolinecolor": "white",
            "range": axis_ranges[2],
        },
        "camera": {"eye": {"x": 1.4, "y": 1.4, "z": 0.9}},
    }
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "black"},
        height=900,
        margin={"l": 0, "r": 0, "t": 58, "b": 0},
        showlegend=False,
        scene=common_scene,
        scene2=common_scene,
    )
    return fig


def synchronized_html(fig):
    body = fig.to_html(
        full_html=True,
        include_plotlyjs=True,
        div_id="pointcloud-compare",
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )
    controls = """
<style>
  #pcd-controls {
    position: fixed;
    top: 12px;
    right: 12px;
    z-index: 9999;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 10px;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.94);
    color: #111827;
    font-family: Arial, sans-serif;
    font-size: 13px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
  }
  #pcd-controls button {
    width: 30px;
    height: 28px;
    border: 1px solid #9ca3af;
    border-radius: 4px;
    background: #ffffff;
    color: #111827;
    cursor: pointer;
    font-size: 18px;
    line-height: 1;
  }
  #pcd-controls button:hover {
    background: #f3f4f6;
  }
  #pcd-size-slider {
    width: 150px;
    accent-color: #2563eb;
  }
  #pcd-point-size {
    min-width: 36px;
    text-align: center;
    font-variant-numeric: tabular-nums;
  }
</style>
<div id="pcd-controls">
  <span>Point size</span>
  <button id="pcd-size-down" title="Decrease point size">-</button>
  <input id="pcd-size-slider" type="range" min="0.2" max="8.0" step="0.1" />
  <span id="pcd-point-size"></span>
  <button id="pcd-size-up" title="Increase point size">+</button>
</div>
"""
    sync_script = """
<script>
(function () {
  const plot = document.getElementById("pointcloud-compare");
  let pointSize = plot.data[0].marker.size || 1.2;
  const sizeLabel = document.getElementById("pcd-point-size");
  const sizeSlider = document.getElementById("pcd-size-slider");
  function updatePointSize(delta) {
    setPointSize(pointSize + delta);
  }
  function setPointSize(value) {
    pointSize = Math.max(0.2, Math.min(8.0, Number(value)));
    sizeLabel.textContent = pointSize.toFixed(1);
    sizeSlider.value = pointSize.toFixed(1);
    Plotly.restyle(plot, {"marker.size": pointSize}, [0, 1]);
  }
  sizeLabel.textContent = pointSize.toFixed(1);
  sizeSlider.value = pointSize.toFixed(1);
  sizeSlider.addEventListener("input", function () {
    setPointSize(sizeSlider.value);
  });
  document.getElementById("pcd-size-down").addEventListener("click", function () {
    updatePointSize(-0.2);
  });
  document.getElementById("pcd-size-up").addEventListener("click", function () {
    updatePointSize(0.2);
  });

  let syncing = false;
  function cameraFromUpdate(update, sceneName) {
    return update[sceneName + ".camera"] || null;
  }
  plot.on("plotly_relayout", function (update) {
    if (syncing) return;
    const sceneCam = cameraFromUpdate(update, "scene");
    const scene2Cam = cameraFromUpdate(update, "scene2");
    if (!sceneCam && !scene2Cam) return;
    syncing = true;
    if (sceneCam) {
      Plotly.relayout(plot, {"scene2.camera": sceneCam}).then(function () {
        syncing = false;
      });
    } else {
      Plotly.relayout(plot, {"scene.camera": scene2Cam}).then(function () {
        syncing = false;
      });
    }
  });
})();
</script>
"""
    return body.replace("</body>", controls + "\n" + sync_script + "\n</body>")


def serve_directory(directory, host, port):
    handler = functools.partial(SimpleHTTPRequestHandler, directory=directory)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Serving viewer at http://{host}:{port}/compare_pointclouds.html")
    print("If running through SSH, use: ssh -L {0}:localhost:{0} user@server".format(port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping viewer.")
    finally:
        server.server_close()


def main():
    args = parse_args()
    pred_path = Path(args.pred)
    gt_path = Path(args.gt)
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)

    print(f"Loading pred: {pred_path}")
    pred_points, pred_colors = load_ply(pred_path)
    print(f"Loading GT:   {gt_path}")
    gt_points, gt_colors = load_ply(gt_path)

    alignment = estimate_alignment(args, pred_points, gt_points)
    pred_points = apply_transform(pred_points, alignment)

    print(f"Pred points before sampling: {len(pred_points):,}")
    print(f"GT points before sampling:   {len(gt_points):,}")
    pred_points, pred_colors = sample_points(pred_points, pred_colors, args.max_points, args.seed)
    gt_points, gt_colors = sample_points(gt_points, gt_colors, args.max_points, args.seed + 1)
    print(f"Pred points shown: {len(pred_points):,}")
    print(f"GT points shown:   {len(gt_points):,}")

    title = f"Predicted vs Ground Truth Point Cloud - alignment: {args.align}"
    fig = make_figure(
        pred_points,
        pred_colors,
        gt_points,
        gt_colors,
        args.point_size,
        title,
        args.color_mode,
    )

    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="pcd_viewer_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compare_pointclouds.html"
    out_path.write_text(synchronized_html(fig), encoding="utf-8")
    print(f"Wrote {out_path}")

    if args.no_serve:
        return
    serve_directory(str(out_dir), args.host, args.port)


if __name__ == "__main__":
    main()
