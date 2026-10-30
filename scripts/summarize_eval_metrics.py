#!/usr/bin/env python3
"""Write rounded per-sample and mean metrics from benchmark output folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


FIELDS = (
    ("ATE", "trajectory", "ATE_RMSE"),
    ("RTE", "trajectory", "RTE_RMSE"),
    ("RRE", "trajectory", "RRE_RMSE"),
    ("Acc", "pcd_after_icp", "acc"),
    ("Comp", "pcd_after_icp", "comp"),
    ("Chamfer", "pcd_after_icp", "chamfer"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--trajectory-camera", default="FRONT")
    parser.add_argument("--metrics-name", default="eval_metrics.json")
    parser.add_argument("--output-name", default="summary.json")
    args = parser.parse_args()

    metric_paths = sorted(args.root.glob(f"*/{args.metrics_name}"))
    if not metric_paths:
        raise SystemExit(f"no {args.metrics_name} files found under {args.root}")

    rows = []
    samples = {}
    print("sample " + " ".join(name for name, _, _ in FIELDS))
    for path in metric_paths:
        with path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        values = [round(float(metrics[group][key]), 2) for _, group, key in FIELDS]
        rows.append(values)
        samples[path.parent.name] = {
            "trajectory": {
                key: values[index]
                for index, (_, group, key) in enumerate(FIELDS)
                if group == "trajectory"
            },
            "pcd_after_icp": {
                key: values[index]
                for index, (_, group, key) in enumerate(FIELDS)
                if group == "pcd_after_icp"
            },
        }
        print(path.parent.name, *(f"{value:.2f}" for value in values))

    # Benchmark summaries intentionally average the displayed per-sample
    # values, rather than averaging their hidden full-precision counterparts.
    means = [
        round(sum(row[index] for row in rows) / len(rows), 2)
        for index in range(len(FIELDS))
    ]
    print(f"MEAN({len(rows)})", *(f"{value:.2f}" for value in means))

    summary = {
        "num_samples": len(rows),
        "trajectory_camera": args.trajectory_camera,
        "samples": samples,
        "average": {
            "trajectory": {
                key: means[index]
                for index, (_, group, key) in enumerate(FIELDS)
                if group == "trajectory"
            },
            "pcd_after_icp": {
                key: means[index]
                for index, (_, group, key) in enumerate(FIELDS)
                if group == "pcd_after_icp"
            },
        },
    }
    output_path = args.root / args.output_name
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary to {output_path}")


if __name__ == "__main__":
    main()
