#!/usr/bin/env python3
"""Print per-sample and mean metrics from direct benchmark output folders."""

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
    args = parser.parse_args()

    metric_paths = sorted(args.root.glob("*/eval_metrics.json"))
    if not metric_paths:
        raise SystemExit(f"no eval_metrics.json files found under {args.root}")

    rows = []
    print("sample " + " ".join(name for name, _, _ in FIELDS))
    for path in metric_paths:
        with path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        values = [float(metrics[group][key]) for _, group, key in FIELDS]
        rows.append(values)
        print(path.parent.name, *(f"{value:.6f}" for value in values))

    means = [sum(row[index] for row in rows) / len(rows) for index in range(len(FIELDS))]
    print(f"MEAN({len(rows)})", *(f"{value:.6f}" for value in means))


if __name__ == "__main__":
    main()
