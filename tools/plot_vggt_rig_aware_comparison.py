#!/usr/bin/env python3
"""Plot VGGT metrics before and after rig-aware optimization.

The script averages each metric equally across all samples that contain both
``sim3_eval_metrics.json`` (before rig-aware) and ``eval_metrics.json`` (after
rig-aware). It creates one grouped bar chart for Waymo and one for NuScenes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPS_ROOT = REPO_ROOT / "exps"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent

BEFORE_FILE = "sim3_eval_metrics.json"
AFTER_FILE = "eval_metrics.json"
BEFORE_COLOR = "#ED7D31"  # deeper orange
AFTER_COLOR = "#5B9BD5"  # deeper light blue

# (display name, JSON section, JSON key)
METRICS = (
    ("ATE", "trajectory", "ATE_RMSE"),
    ("RTE", "trajectory", "RTE_RMSE"),
    ("RRE", "trajectory", "RRE_RMSE"),
    ("Accuracy", "pcd_after_icp", "acc"),
    ("Completeness", "pcd_after_icp", "comp"),
    ("Chamfer", "pcd_after_icp", "chamfer"),
)

DATASETS = {
    "Waymo": Path("waymo-multiview/reproduce-b727909/VGGT"),
    "NuScenes": Path("nuscenes-multiview/reproduce-b727909/VGGT"),
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def metric_value(data: dict[str, Any], section: str, key: str, path: Path) -> float:
    try:
        return float(data[section][key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid metric {section}.{key} in {path}") from exc


def load_dataset_means(model_dir: Path) -> tuple[list[str], dict[str, list[float]]]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"VGGT result directory does not exist: {model_dir}")

    sample_dirs = sorted(path for path in model_dir.iterdir() if path.is_dir())
    paired_samples: list[tuple[Path, Path, Path]] = []
    incomplete: list[str] = []
    for sample_dir in sample_dirs:
        before_path = sample_dir / BEFORE_FILE
        after_path = sample_dir / AFTER_FILE
        if before_path.is_file() and after_path.is_file():
            paired_samples.append((sample_dir, before_path, after_path))
        elif before_path.exists() or after_path.exists():
            incomplete.append(sample_dir.name)

    if incomplete:
        raise RuntimeError(
            "Samples missing one side of the comparison: " + ", ".join(incomplete)
        )
    if not paired_samples:
        raise RuntimeError(f"No complete samples found under {model_dir}")

    values = {
        "Before rig-aware": [[] for _ in METRICS],
        "After rig-aware": [[] for _ in METRICS],
    }
    for _, before_path, after_path in paired_samples:
        before = read_json(before_path)
        after = read_json(after_path)
        for index, (_, section, key) in enumerate(METRICS):
            values["Before rig-aware"][index].append(
                metric_value(before, section, key, before_path)
            )
            values["After rig-aware"][index].append(
                metric_value(after, section, key, after_path)
            )

    means = {
        stage: [fmean(metric_values) for metric_values in stage_values]
        for stage, stage_values in values.items()
    }
    return [sample.name for sample, _, _ in paired_samples], means


def value_label(value: float) -> str:
    return f"{value:.4f}"


def plot_dataset(
    dataset: str,
    sample_names: list[str],
    means: dict[str, list[float]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(13, 7.2), facecolor="white")
    stages = ("Before rig-aware", "After rig-aware")
    metric_names = [metric[0] for metric in METRICS]
    positions = list(range(len(METRICS)))
    bar_width = 0.36
    before_values = means[stages[0]]
    after_values = means[stages[1]]
    before_positions = [position - bar_width / 2 for position in positions]
    after_positions = [position + bar_width / 2 for position in positions]

    before_bars = ax.bar(
        before_positions,
        before_values,
        width=bar_width,
        color=BEFORE_COLOR,
        edgecolor="white",
        linewidth=1.0,
        label=stages[0],
        zorder=3,
    )
    after_bars = ax.bar(
        after_positions,
        after_values,
        width=bar_width,
        color=AFTER_COLOR,
        edgecolor="white",
        linewidth=1.0,
        label=stages[1],
        zorder=3,
    )

    maximum = max([*before_values, *after_values])
    upper = maximum * 1.20 if maximum > 0 else 1.0
    ax.set_ylim(0, upper)
    ax.set_xticks(positions)
    ax.set_xticklabels(metric_names, fontsize=11, fontweight="bold")
    ax.set_ylabel("Average error", fontsize=16, fontweight="bold", labelpad=10)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.30, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=13)

    for before_bar, after_bar, before, after in zip(
        before_bars, after_bars, before_values, after_values
    ):
        before_y = before + upper * 0.012
        after_y = after + upper * 0.012
        if abs(before_y - after_y) < upper * 0.045:
            if before >= after:
                before_y += upper * 0.040
            else:
                after_y += upper * 0.040

        for bar, value, label_y in (
            (before_bar, before, before_y),
            (after_bar, after, after_y),
        ):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                value_label(value),
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                color="#333333",
            )

    fig.suptitle(
        f"VGGT on {dataset} — mean over {len(sample_names)} samples",
        fontsize=18,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.920,
        "All metrics are errors (lower is better)",
        ha="center",
        fontsize=10.5,
        color="#666666",
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0.025, 0.025, 0.975, 0.88))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_summary(
    dataset: str, sample_names: list[str], means: dict[str, list[float]]
) -> None:
    print(f"\n{dataset}: {len(sample_names)} samples")
    print(f"Samples: {', '.join(sample_names)}")
    print(f"{'Metric':<14} {'Before':>12} {'After':>12}")
    for index, (metric_name, _, _) in enumerate(METRICS):
        before = means["Before rig-aware"][index]
        after = means["After rig-aware"][index]
        print(f"{metric_name:<14} {before:>12.6f} {after:>12.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exps-root",
        type=Path,
        default=DEFAULT_EXPS_ROOT,
        help=f"Experiment root (default: {DEFAULT_EXPS_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Chart output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for dataset, relative_model_dir in DATASETS.items():
        sample_names, means = load_dataset_means(args.exps_root / relative_model_dir)
        output_path = args.output_dir / f"vggt_{dataset.lower()}_rig_aware_comparison.png"
        plot_dataset(dataset, sample_names, means, output_path)
        print_summary(dataset, sample_names, means)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
