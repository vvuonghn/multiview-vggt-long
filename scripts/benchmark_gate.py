#!/usr/bin/env python3
"""Select the Waymo winner and report the frozen NuScenes gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


METRICS = {
    "ATE": ("trajectory", "ATE_RMSE"),
    "RTE": ("trajectory", "RTE_RMSE"),
    "RRE": ("trajectory", "RRE_RMSE"),
    "Chamfer": ("pcd_after_icp", "chamfer"),
}


def load_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {name: float(data[group][key]) for name, (group, key) in METRICS.items()}


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("cannot average an empty metric list")
    return {key: sum(row[key] for row in rows) / len(rows) for key in METRICS}


def select_waymo(args: argparse.Namespace) -> None:
    accepted: list[tuple[str, dict[str, float]]] = []
    for model in args.models:
        rows = []
        valid = True
        for scene in args.scenes:
            try:
                candidate = load_metrics(args.candidate_root / model / scene / "eval_metrics.json")
                baseline = load_metrics(args.baseline_root / model / scene / "eval_metrics.json")
            except FileNotFoundError as exc:
                print(f"REJECT {model}: missing {exc.args[0]}", file=sys.stderr)
                valid = False
                break
            for metric in ("ATE", "RTE", "Chamfer"):
                if candidate[metric] > 1.10 * baseline[metric]:
                    print(
                        f"REJECT {model}/{scene}: {metric} {candidate[metric]:.6f} "
                        f"> 110% baseline {baseline[metric]:.6f}",
                        file=sys.stderr,
                    )
                    valid = False
            rows.append(candidate)
        if valid:
            model_mean = mean(rows)
            accepted.append((model, model_mean))
            print(f"PASS {model}: {model_mean}", file=sys.stderr)

    if not accepted:
        raise SystemExit("No Waymo candidate passed the gate")
    best_rre = min(row["RRE"] for _, row in accepted)
    tied = [item for item in accepted if item[1]["RRE"] <= best_rre + 0.01]
    tied.sort(key=lambda item: (item[1]["Chamfer"], item[1]["ATE"], item[1]["RRE"]))
    print(tied[0][0])


def report_nuscenes(args: argparse.Namespace) -> None:
    candidate = mean(
        [
            load_metrics(args.candidate_root / args.model / scene / "eval_metrics.json")
            for scene in args.scenes
        ]
    )
    baseline = mean(
        [
            load_metrics(args.baseline_root / args.model / scene / "eval_metrics.json")
            for scene in args.scenes
        ]
    )
    change = {key: 100.0 * (candidate[key] / baseline[key] - 1.0) for key in METRICS}
    print(f"Frozen baseline ({args.model}): {baseline}")
    print(f"Improved candidate ({args.model}): {candidate}")
    print(f"Relative change (%; lower is better): {change}")
    if candidate["RRE"] > 1.10 * baseline["RRE"]:
        print("GATE: dataset-specific only (mean NuScenes RRE regressed by more than 10%).")
    else:
        print("GATE: eligible as shared default.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    select = subparsers.add_parser("select-waymo")
    select.add_argument("--candidate-root", type=Path, required=True)
    select.add_argument("--baseline-root", type=Path, required=True)
    select.add_argument("--models", nargs="+", required=True)
    select.add_argument("--scenes", nargs="+", required=True)
    select.set_defaults(func=select_waymo)

    report = subparsers.add_parser("report-nuscenes")
    report.add_argument("--candidate-root", type=Path, required=True)
    report.add_argument("--baseline-root", type=Path, required=True)
    report.add_argument("--model", required=True)
    report.add_argument("--scenes", nargs="+", required=True)
    report.set_defaults(func=report_nuscenes)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
