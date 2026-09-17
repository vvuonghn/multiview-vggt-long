#!/usr/bin/env python3
"""Export predicted/GT trajectories and multi-camera frustums as PLY meshes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


WAYMO_CAMERAS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
NUSCENES_CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_BACK_LEFT", "CAM_BACK",
    "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT",
)
COLORS = {
    "FRONT": (255, 190, 0), "FRONT_LEFT": (34, 201, 173),
    "FRONT_RIGHT": (183, 122, 232), "SIDE_LEFT": (239, 65, 54),
    "SIDE_RIGHT": (7, 94, 216), "CAM_FRONT": (255, 190, 0),
    "CAM_FRONT_LEFT": (34, 201, 173), "CAM_BACK_LEFT": (239, 65, 54),
    "CAM_BACK": (120, 120, 120), "CAM_BACK_RIGHT": (7, 94, 216),
    "CAM_FRONT_RIGHT": (183, 122, 232),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-root", type=Path, default=Path(__file__).parent / "Pose")
    parser.add_argument("--pose-path", type=Path, help="Export one camera_poses_all_views.txt file")
    parser.add_argument("--dataset", choices=("waymo", "nuscenes"))
    parser.add_argument("--method-prefix")
    parser.add_argument(
        "--gt-dir",
        type=Path,
        help="GT scene directory. Only valid with --pose-path.",
    )
    parser.add_argument(
        "--intrinsics-dir",
        type=Path,
        help="Directory containing intrinsic_all_views.txt. Only valid with --pose-path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output PLY path. Defaults to pose_vs_GT_mesh.ply beside --pose-path.",
    )
    parser.add_argument("--step", type=int, default=5, help="Draw cameras every N frames")
    parser.add_argument("--frustum-length", type=float, default=3.5)
    parser.add_argument("--camera-radius", type=float, default=0.15)
    parser.add_argument("--trajectory-radius", type=float, default=0.10)
    parser.add_argument("--body-radius", type=float, default=0.18)
    return parser.parse_args()


def load_prediction(path: Path, camera_count: int) -> np.ndarray:
    poses = np.loadtxt(path, dtype=np.float64).reshape(-1, 4, 4)
    if len(poses) % camera_count:
        raise ValueError(f"Pose count in {path} is not divisible by {camera_count}")
    return poses.reshape(-1, camera_count, 4, 4)


def load_gt(path: Path, cameras: tuple[str, ...]) -> np.ndarray:
    groups = []
    for camera in cameras:
        files = sorted((path / "cam2world" / camera).glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No GT poses for {camera} in {path}")
        groups.append(np.stack([np.loadtxt(file, dtype=np.float64) for file in files]))
    count = min(map(len, groups))
    return np.stack([group[:count] for group in groups], axis=1)


def load_intrinsics(pose_dir: Path, fallback: Path, camera_count: int) -> np.ndarray:
    for path in (pose_dir / "intrinsic_all_views.txt", fallback / "intrinsic_all_views.txt"):
        if path.is_file():
            values = np.loadtxt(path, dtype=np.float64).reshape(-1, 4)
            if len(values) % camera_count:
                raise ValueError(f"Unexpected intrinsic count in {path}: {len(values)}")
            return values.reshape(-1, camera_count, 4)[0]
    raise FileNotFoundError(f"No intrinsic_all_views.txt in {pose_dir} or {fallback}")


def resample(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points.copy()
    old_t, new_t = np.linspace(0, 1, len(points)), np.linspace(0, 1, count)
    return np.column_stack([np.interp(new_t, old_t, points[:, axis]) for axis in range(3)])


def align_to_gt(prediction: np.ndarray, gt: np.ndarray) -> np.ndarray:
    source = prediction[:, 0, :3, 3]
    target = resample(gt[:, 0, :3, 3], len(prediction))
    source_mean, target_mean = source.mean(0), target.mean(0)
    source_centered, target_centered = source - source_mean, target - target_mean
    u, singular, vt = np.linalg.svd(target_centered.T @ source_centered / len(source))
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vt
    variance = np.mean(np.sum(source_centered**2, axis=1))
    if variance <= 1e-15:
        raise ValueError("Prediction trajectory has zero variance")
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    output = prediction.copy()
    output[:, :, :3, :3] = np.einsum("ij,tcjk->tcik", rotation, prediction[:, :, :3, :3])
    output[:, :, :3, 3] = (
        scale * np.einsum("ij,tcj->tci", rotation, prediction[:, :, :3, 3]) + translation
    )
    return output


class Mesh:
    def __init__(self) -> None:
        self.xyz: list[np.ndarray] = []
        self.rgb: list[np.ndarray] = []
        self.faces: list[tuple[int, int, int]] = []

    def add(self, xyz: np.ndarray, faces: list[tuple[int, int, int]], color: tuple[int, int, int]) -> None:
        offset = sum(map(len, self.xyz))
        self.xyz.append(np.asarray(xyz, dtype=np.float32))
        self.rgb.append(np.tile(np.asarray(color, dtype=np.uint8), (len(xyz), 1)))
        self.faces.extend(tuple(offset + i for i in face) for face in faces)

    def cylinder(self, start, end, radius, color, sides=10) -> None:
        start, end = np.asarray(start), np.asarray(end)
        direction = end - start
        if np.linalg.norm(direction) <= 1e-12:
            return
        direction /= np.linalg.norm(direction)
        reference = np.array((0., 0., 1.))
        if abs(direction @ reference) > .9:
            reference = np.array((0., 1., 0.))
        u = np.cross(direction, reference)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        angles = np.arange(sides) * 2 * np.pi / sides
        ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
        xyz = np.vstack((start + ring, end + ring, start, end))
        faces = []
        for i in range(sides):
            j = (i + 1) % sides
            faces += [(i, j, sides + j), (i, sides + j, sides + i),
                      (2 * sides, j, i), (2 * sides + 1, sides + i, sides + j)]
        self.add(xyz, faces, color)

    def polyline(self, points, radius, color) -> None:
        for start, end in zip(points[:-1], points[1:]):
            self.cylinder(start, end, radius, color)

    def sphere(self, center, radius, color, rows=8, columns=12) -> None:
        xyz = [center + np.array((0., 0., radius))]
        for row in range(1, rows):
            phi = np.pi * row / rows
            for column in range(columns):
                theta = 2 * np.pi * column / columns
                xyz.append(center + radius * np.array((np.sin(phi) * np.cos(theta),
                                                        np.sin(phi) * np.sin(theta), np.cos(phi))))
        xyz.append(center - np.array((0., 0., radius)))
        faces, south = [], len(xyz) - 1
        for column in range(columns):
            nxt = (column + 1) % columns
            faces.append((0, 1 + column, 1 + nxt))
            for row in range(rows - 2):
                a, b = 1 + row * columns, 1 + (row + 1) * columns
                faces += [(a + column, b + column, b + nxt), (a + column, b + nxt, a + nxt)]
            last = 1 + (rows - 2) * columns
            faces.append((south, last + nxt, last + column))
        self.add(np.asarray(xyz), faces, color)

    def write(self, path: Path, comments: list[str]) -> None:
        xyz, rgb = np.concatenate(self.xyz), np.concatenate(self.rgb)
        vertices = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                              ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        vertices["x"], vertices["y"], vertices["z"] = xyz.T
        vertices["red"], vertices["green"], vertices["blue"] = rgb.T
        faces = np.empty(len(self.faces), dtype=[("vertex_indices", "O")])
        faces["vertex_indices"] = [np.asarray(face, dtype=np.int32) for face in self.faces]
        path.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(vertices, "vertex"), PlyElement.describe(faces, "face")],
                text=False, comments=comments).write(path)


def frustum(pose: np.ndarray, intrinsic: np.ndarray, length: float) -> np.ndarray:
    fx, fy, cx, cy = intrinsic
    pixels = np.array(((0, 0), (2 * cx, 0), (2 * cx, 2 * cy), (0, 2 * cy)))
    rays = np.column_stack(((pixels[:, 0] - cx) / fx, (pixels[:, 1] - cy) / fy, np.ones(4)))
    rays *= length / np.linalg.norm(rays, axis=1, keepdims=True)
    local = np.vstack((np.zeros(3), rays))
    return local @ pose[:3, :3].T + pose[:3, 3]


def render(
    path: Path,
    gt_dir: Path,
    intrinsic_dir: Path,
    cameras: tuple[str, ...],
    args: argparse.Namespace,
    output: Path | None = None,
) -> Path:
    gt = load_gt(gt_dir, cameras)
    poses = align_to_gt(load_prediction(path, len(cameras)), gt)
    intrinsics = load_intrinsics(path.parent, intrinsic_dir, len(cameras))
    body = poses[:, :, :3, 3].mean(axis=1)
    gt_body = gt[:, :, :3, 3].mean(axis=1)
    mesh = Mesh()
    mesh.polyline(body, args.trajectory_radius, (0, 0, 0))
    mesh.polyline(gt_body, args.trajectory_radius, (40, 255, 70))
    frames = list(range(0, len(poses), args.step))
    if frames[-1] != len(poses) - 1:
        frames.append(len(poses) - 1)
    edges = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))
    for frame in frames:
        mesh.sphere(body[frame], args.body_radius, (20, 20, 20))
        for index, camera in enumerate(cameras):
            vertices = frustum(poses[frame, index], intrinsics[index], args.frustum_length)
            for a, b in edges:
                mesh.cylinder(vertices[a], vertices[b], args.camera_radius, COLORS[camera])
    output = output or path.parent / "pose_vs_GT_mesh.ply"
    mesh.write(output, [f"method: {path.parent.name}", f"camera_order: {','.join(cameras)}",
                        "prediction trajectory: black; GT trajectory: green",
                        "prediction Sim3-aligned to GT using FRONT trajectory"])
    return output


def main() -> None:
    args = parse_args()
    if not args.pose_path and (args.gt_dir or args.intrinsics_dir or args.output):
        raise ValueError("--gt-dir, --intrinsics-dir, and --output require --pose-path")
    if args.step < 1 or min(args.frustum_length, args.camera_radius,
                            args.trajectory_radius, args.body_radius) <= 0:
        raise ValueError("--step and all mesh dimensions must be positive")
    paths = [args.pose_path.resolve()] if args.pose_path else sorted(
        args.pose_root.resolve().glob("*/*/*/camera_poses_all_views.txt"))
    if args.dataset:
        paths = [path for path in paths if path.parts[-4] == args.dataset]
    if args.method_prefix:
        paths = [path for path in paths if path.parent.name.startswith(args.method_prefix)]
    if not paths or not all(path.is_file() for path in paths):
        raise FileNotFoundError("No matching camera_poses_all_views.txt files")
    repo = Path(__file__).resolve().parents[2]
    for number, path in enumerate(paths, 1):
        dataset, scene, method = path.parts[-4:-1]
        if dataset == "waymo":
            cameras, default_gt_dir = WAYMO_CAMERAS, repo / "data" / "waymo" / scene
        elif dataset == "nuscenes":
            cameras, default_gt_dir = NUSCENES_CAMERAS, repo / "data" / "nuscenes" / scene
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")
        model = "VGGT-Omega" if "Omega" in method else "VGGT"
        default_intrinsics = repo / "exps" / f"{dataset}-multiview" / model / scene
        gt_dir = args.gt_dir.resolve() if args.gt_dir else default_gt_dir
        intrinsics = args.intrinsics_dir.resolve() if args.intrinsics_dir else default_intrinsics
        output = render(path, gt_dir, intrinsics, cameras, args, args.output)
        print(f"[{number}/{len(paths)}] {dataset}/{scene}/{method} -> {output}", flush=True)


if __name__ == "__main__":
    main()
