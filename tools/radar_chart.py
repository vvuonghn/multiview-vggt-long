#!/usr/bin/env python3
"""Compare AVG metrics of Waymo VGGT methods with paired stacked bars."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "exps/waymo-multiview/waymo_result.json"
DEFAULT_WAYMO_INPUT = DEFAULT_INPUT
DEFAULT_NUSCENES_INPUT = REPO_ROOT / "exps/nuscenes-multiview/nuScenes_result.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
DEFAULT_COMBINED_OUTPUT = DEFAULT_OUTPUT_DIR / "waymo_nuscenes_all_models_stacked_bar.png"

POSE_METRICS = ("ATE", "RTE", "RRE")
RECON_METRICS = ("Acc", "Com", "Cha")
METRICS = (*POSE_METRICS, *RECON_METRICS)
METHOD_ORDER = ("VGGT-SLAM", "VGGT-Long", "TALO", "Ours")
MODEL_GROUPS = ("VGGT", "VGGT-Omega", "MapAnything", "Pi3")

POSE_COLOR = "#3572C6"
RECON_COLOR = "#E68A2E"
METHOD_COLORS = {
    "VGGT-Long": "#4C78A8",
    "VGGT-SLAM": "#9C9C9C",
    "TALO": "#54A24B",
    "Ours": "#D62728",
}
RECON_COLORS = ("#E15759", "#F28E2B", "#EDC948")
POSE_COLORS = ("#4E79A7", "#59A14F", "#B07AA1")


def _avg(metrics: dict[str, Any], section_name: str) -> dict[str, float]:
    avg_key = next((key for key in metrics if key.lower() == "avg"), None)
    if avg_key is None:
        raise KeyError(f"Không tìm thấy kết quả Avg trong '{section_name}'")
    return metrics[avg_key]


def load_avg_results(
    json_path: Path, model_group: str
) -> tuple[str, dict[str, list[float]]]:
    """Read only Avg values for the four methods in one model group."""
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    try:
        group_results = data["results"][model_group]
    except KeyError as exc:
        raise KeyError(f"JSON không có model group 'results.{model_group}'") from exc

    missing = [method for method in METHOD_ORDER if method not in group_results]
    if missing:
        raise KeyError(f"{model_group} thiếu method: {', '.join(missing)}")

    results: dict[str, list[float]] = {}
    for method in METHOD_ORDER:
        result = group_results[method]
        try:
            pose = _avg(result["camera_trajectory"], "camera_trajectory")
            recon = _avg(result["reconstructed_geometry"], "reconstructed_geometry")
            values = [float(pose[name]) for name in POSE_METRICS]
            values.extend(float(recon[name]) for name in RECON_METRICS)
        except KeyError as exc:
            raise KeyError(f"Method '{method}' thiếu metric bắt buộc: {exc}") from exc
        results[method] = values

    return str(data.get("dataset", "Waymo")), results


def draw_stacked_bar_chart(
    dataset: str,
    model_group: str,
    results: dict[str, list[float]],
    output_path: Path,
    show: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7.5), facecolor="white")
    group_positions = list(range(len(METHOD_ORDER)))
    bar_width = 0.16
    recon_positions = [x - bar_width / 2 for x in group_positions]
    pose_positions = [x + bar_width / 2 for x in group_positions]

    ours_index = METHOD_ORDER.index("Ours")
    ax.axvspan(ours_index - 0.48, ours_index + 0.48, color="#D62728", alpha=0.045, zorder=0)

    recon_bottom = [0.0] * len(METHOD_ORDER)
    for metric_offset, (metric, color) in enumerate(zip(RECON_METRICS, RECON_COLORS)):
        values = [results[method][len(POSE_METRICS) + metric_offset] for method in METHOD_ORDER]
        ax.bar(
            recon_positions,
            values,
            bar_width,
            bottom=recon_bottom,
            color=color,
            edgecolor="none",
            linewidth=0,
            label=metric,
            zorder=3,
        )
        recon_bottom = [bottom + value for bottom, value in zip(recon_bottom, values)]

    pose_bottom = [0.0] * len(METHOD_ORDER)
    for metric_offset, (metric, color) in enumerate(zip(POSE_METRICS, POSE_COLORS)):
        values = [results[method][metric_offset] for method in METHOD_ORDER]
        ax.bar(
            pose_positions,
            values,
            bar_width,
            bottom=pose_bottom,
            color=color,
            edgecolor="none",
            linewidth=0,
            label=metric,
            zorder=3,
        )
        pose_bottom = [bottom + value for bottom, value in zip(pose_bottom, values)]

    ax.set_xticks(group_positions)
    ax.set_xticklabels(METHOD_ORDER, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", pad=30)
    for tick, method in zip(ax.get_xticklabels(), METHOD_ORDER):
        tick.set_color(METHOD_COLORS[method])
    for recon_x, pose_x in zip(recon_positions, pose_positions):
        ax.text(
            recon_x,
            -0.025,
            "3D",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color=RECON_COLOR,
            fontweight="bold",
        )
        ax.text(
            pose_x,
            -0.025,
            "Pose",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color=POSE_COLOR,
            fontweight="bold",
        )

    maximum_total = max([*recon_bottom, *pose_bottom])
    ax.set_ylim(0, maximum_total * 1.10)
    ax.set_ylabel("Stacked AVG error", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"{model_group} methods — {dataset} AVG",
        fontsize=18,
        fontweight="bold",
        y=0.97,
    )
    ax.set_title(
        "Two stacked bars per method · lower is better",
        fontsize=11,
        color="#666666",
        pad=13,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        title="3D reconstruction                         Camera pose",
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        frameon=False,
        fontsize=10,
    )
    fig.tight_layout(rect=(0.03, 0.10, 0.98, 0.92))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def draw_compact_panel(
    ax: Any,
    model_group: str,
    results: dict[str, list[float]],
    show_ylabel: bool,
) -> None:
    """Draw one compact model panel for the combined 2x4 figure."""
    positions = list(range(len(METHOD_ORDER)))
    bar_width = 0.16
    recon_positions = [x - bar_width / 2 for x in positions]
    pose_positions = [x + bar_width / 2 for x in positions]

    ours_index = METHOD_ORDER.index("Ours")
    ax.axvspan(ours_index - 0.47, ours_index + 0.47, color="#D62728", alpha=0.045, zorder=0)

    recon_bottom = [0.0] * len(METHOD_ORDER)
    for metric_offset, (metric, color) in enumerate(zip(RECON_METRICS, RECON_COLORS)):
        values = [results[method][len(POSE_METRICS) + metric_offset] for method in METHOD_ORDER]
        ax.bar(
            recon_positions,
            values,
            bar_width,
            bottom=recon_bottom,
            color=color,
            edgecolor="none",
            linewidth=0,
            label=metric,
            zorder=3,
        )
        recon_bottom = [bottom + value for bottom, value in zip(recon_bottom, values)]

    pose_bottom = [0.0] * len(METHOD_ORDER)
    for metric_offset, (metric, color) in enumerate(zip(POSE_METRICS, POSE_COLORS)):
        values = [results[method][metric_offset] for method in METHOD_ORDER]
        ax.bar(
            pose_positions,
            values,
            bar_width,
            bottom=pose_bottom,
            color=color,
            edgecolor="none",
            linewidth=0,
            label=metric,
            zorder=3,
        )
        pose_bottom = [bottom + value for bottom, value in zip(pose_bottom, values)]

    ax.set_ylim(0, max([*recon_bottom, *pose_bottom]) * 1.10)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ("VGGT-SLAM", "VGGT-Long", "TALO", "Ours"),
        rotation=18,
        ha="right",
        fontsize=8,
        fontweight="bold",
    )
    for tick, method in zip(ax.get_xticklabels(), METHOD_ORDER):
        tick.set_color(METHOD_COLORS[method])
    ax.set_title(model_group, fontsize=13, fontweight="bold", pad=8)
    ax.set_ylabel("Stacked AVG error" if show_ylabel else "", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.30, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_combined_chart(
    waymo_path: Path,
    nuscenes_path: Path,
    output_path: Path,
    show: bool = False,
) -> None:
    """Draw Waymo (top) and NuScenes (bottom), four model groups each."""
    fig, axes = plt.subplots(2, 4, figsize=(21, 10), facecolor="white")
    datasets = (("Waymo", waymo_path), ("NuScenes", nuscenes_path))

    for row, (row_label, json_path) in enumerate(datasets):
        for column, model_group in enumerate(MODEL_GROUPS):
            _, results = load_avg_results(json_path, model_group)
            draw_compact_panel(
                axes[row, column],
                model_group,
                results,
                show_ylabel=column == 0,
            )
        axes[row, 0].text(
            -0.27,
            0.5,
            row_label,
            transform=axes[row, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="#333333",
        )

    fig.suptitle(
        "Waymo and NuScenes — AVG stacked errors",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        "Left bar: 3D reconstruction · Right bar: Camera pose · Lower is better",
        ha="center",
        fontsize=11,
        color="#666666",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="3D reconstruction                         Camera pose",
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        frameon=False,
        fontsize=10,
    )
    fig.tight_layout(rect=(0.045, 0.09, 0.99, 0.92), h_pad=2.8, w_pad=1.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vẽ stacked bar AVG cho VGGT, VGGT-Omega, MapAnything và Pi3."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="File JSON đầu vào")
    parser.add_argument(
        "--group",
        choices=("all", *MODEL_GROUPS),
        default="all",
        help="Model group cần vẽ; mặc định vẽ tất cả",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Thư mục chứa ảnh đầu ra",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Gộp Waymo và NuScenes thành một ảnh 2x4",
    )
    parser.add_argument("--show", action="store_true", help="Hiển thị biểu đồ sau khi lưu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.combined:
        draw_combined_chart(
            DEFAULT_WAYMO_INPUT,
            DEFAULT_NUSCENES_INPUT,
            DEFAULT_COMBINED_OUTPUT,
            args.show,
        )
        print(f"Đã lưu combined chart: {DEFAULT_COMBINED_OUTPUT.resolve()}")
        return

    groups = MODEL_GROUPS if args.group == "all" else (args.group,)
    for model_group in groups:
        dataset, results = load_avg_results(args.input, model_group)
        dataset_slug = dataset.lower().replace("-", "_")
        slug = model_group.lower().replace("-", "_")
        output_path = args.output_dir / f"{dataset_slug}_{slug}_methods_stacked_bar.png"
        draw_stacked_bar_chart(dataset, model_group, results, output_path, args.show)
        print(f"Đã lưu stacked bar chart: {output_path.resolve()}")


if __name__ == "__main__":
    main()
