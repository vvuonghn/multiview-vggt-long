#!/usr/bin/env python3

import argparse
import hashlib
from pathlib import Path

import numpy as np
from plyfile import PlyData


def md5_file(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ply_xyz_t_rgb(path):
    ply = PlyData.read(path)
    vertex = ply["vertex"].data
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    rgb = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1).astype(np.float64)
    t = None
    if "t" in vertex.dtype.names:
        t = np.asarray(vertex["t"], dtype=np.float64)
    return xyz, rgb, t


def compare_arrays(name, a, b, atol, rtol):
    same_shape = a.shape == b.shape
    max_abs = np.inf
    ok = False
    if same_shape:
        if a.dtype == np.bool_ or b.dtype == np.bool_:
            diff = np.logical_xor(a, b)
            max_abs = int(diff.sum())
            ok = bool(np.array_equal(a, b))
        else:
            diff = np.abs(a - b)
            max_abs = float(diff.max()) if diff.size else 0.0
            ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    print(f"{name}: shape {a.shape} vs {b.shape}, max_abs={max_abs:.6g}, ok={ok}")
    return ok


def compare_cameras(serial_dir, parallel_dir, atol, rtol):
    serial = np.load(serial_dir / "cameras.npz")
    parallel = np.load(parallel_dir / "cameras.npz")
    keys = ["R", "T", "K", "time_stamps", "is_val_list"]
    ok = True
    print("\n[cameras.npz]")
    for key in keys:
        ok = compare_arrays(key, serial[key], parallel[key], atol, rtol) and ok
    return ok


def compare_camera_poses(serial_dir, parallel_dir, atol, rtol):
    serial_path = serial_dir / "camera_poses.txt"
    parallel_path = parallel_dir / "camera_poses.txt"
    serial = np.loadtxt(serial_path)
    parallel = np.loadtxt(parallel_path)
    print("\n[camera_poses.txt]")
    return compare_arrays("camera_poses", serial, parallel, atol, rtol)


def compare_images(serial_dir, parallel_dir, max_mismatches=10):
    serial_images = sorted((serial_dir / "image").glob("*.jpg"))
    parallel_images = sorted((parallel_dir / "image").glob("*.jpg"))
    print("\n[images]")
    print(f"count: {len(serial_images)} vs {len(parallel_images)}")
    if len(serial_images) != len(parallel_images):
        return False

    mismatches = []
    for src, dst in zip(serial_images, parallel_images):
        if src.name != dst.name or md5_file(src) != md5_file(dst):
            mismatches.append((src.name, dst.name))
            if len(mismatches) >= max_mismatches:
                break
    if mismatches:
        print("mismatches:")
        for src_name, dst_name in mismatches:
            print(f"  {src_name} vs {dst_name}")
        return False
    print("all image hashes match: True")
    return True


def summarize_pointcloud(label, path):
    xyz, rgb, t = load_ply_xyz_t_rgb(path)
    print(f"{label}: points={xyz.shape[0]}")
    print(f"{label}: xyz_min={xyz.min(axis=0)}")
    print(f"{label}: xyz_max={xyz.max(axis=0)}")
    print(f"{label}: xyz_mean={xyz.mean(axis=0)}")
    print(f"{label}: rgb_mean={rgb.mean(axis=0)}")
    if t is not None:
        unique_t = np.unique(t)
        print(f"{label}: t_range=({t.min()}, {t.max()}), unique_t={unique_t.size}")
    return xyz, rgb, t


def compare_pointclouds(serial_dir, parallel_dir, atol, rtol):
    print("\n[points3d.ply]")
    serial_xyz, serial_rgb, serial_t = summarize_pointcloud("serial", serial_dir / "points3d.ply")
    parallel_xyz, parallel_rgb, parallel_t = summarize_pointcloud("parallel", parallel_dir / "points3d.ply")

    exact_possible = serial_xyz.shape == parallel_xyz.shape
    ok = exact_possible
    if exact_possible:
        ok = compare_arrays("xyz", serial_xyz, parallel_xyz, atol, rtol) and ok
        ok = compare_arrays("rgb", serial_rgb, parallel_rgb, atol, rtol) and ok
        if serial_t is not None and parallel_t is not None:
            ok = compare_arrays("t", serial_t, parallel_t, atol, rtol) and ok
    else:
        print("exact point comparison skipped: point counts differ")

    print("note: with --downsample_ratio < 1.0, exact PLY equality is not expected unless sampling is seeded identically.")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Compare serial and multi-process Waymo extraction outputs.")
    parser.add_argument("serial_dir", type=Path)
    parser.add_argument("parallel_dir", type=Path)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()

    serial_dir = args.serial_dir
    parallel_dir = args.parallel_dir
    checks = [
        compare_images(serial_dir, parallel_dir),
        compare_cameras(serial_dir, parallel_dir, args.atol, args.rtol),
        compare_camera_poses(serial_dir, parallel_dir, args.atol, args.rtol),
        compare_pointclouds(serial_dir, parallel_dir, args.atol, args.rtol),
    ]
    print("\n[summary]")
    print(f"all exact checks passed: {all(checks)}")


if __name__ == "__main__":
    main()
# python scripts/compare_waymo_extracts.py \
# data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411 \
# data/waymo_open_dataset_v_1_4_3/extract/segment-4058410353286511411_cpu_mp
