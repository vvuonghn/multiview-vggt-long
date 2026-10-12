# -*- coding: utf-8 -*-
import argparse
from collections import OrderedDict
import json
import math
import re
from pathlib import Path


SEQUENCES = [
    "163453191685903",
    "183829460855609",
    "315615587265462",
    "346181117917711",
    "405841035328651",
    "520018670674820",
    "610454533463565",
]

POSE_METRICS = ["ATE", "RTE", "RRE"]
RECON_METRICS = ["Acc.", "Com.", "Cha."]
POSE_METRIC_KEYS = ["ATE_RMSE", "RTE_RMSE", "RRE_RMSE"]
RECON_METRIC_KEYS = ["acc", "comp", "chamfer"]
EXP_BASE_ROOT = Path(__file__).resolve().parent / "exps/waymo-multiview"
EXPS_ROOT = Path(__file__).resolve().parent / "exps"
DEFAULT_EXP_NAME = "improve-rre/joint-visual-multiscale"
LEGACY_METHOD_DIRS = ("sim3", "sim3+rig_aware")
MODEL_ORDER = ("VGGT", "VGGT-Omega", "Pi3", "Map")
# Kept as an alias for callers that import the original public constant.
METHOD_DIRS = LEGACY_METHOD_DIRS
PLOT_FILENAME = "trajectory_vs_pcd_after_icp.png"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def zero_scores(metrics):
    return {seq: tuple([0.0] * len(metrics)) for seq in SEQUENCES}


def find_sequence_dir(exp_root, sequence):
    """Return the sample directory matching a (possibly shortened) sequence ID."""
    return next(
        (
            child
            for child in sorted(exp_root.iterdir())
            if child.is_dir() and child.name.startswith(sequence)
        ),
        None,
    )


def discover_method_paths(exp_root):
    """Map report labels to metric directories for old and new output layouts."""
    sequence_dirs = [
        child
        for child in sorted(exp_root.iterdir())
        if child.is_dir()
    ]
    method_paths = OrderedDict()

    # New benchmark layout: <exp>/<sequence>/eval_metrics.json.
    if any((sequence_dir / "eval_metrics.json").is_file() for sequence_dir in sequence_dirs):
        method_paths[exp_root.name] = Path(".")

    # Original layout: <exp>/<sequence>/<method>/eval_metrics.json. Discover
    # additional evaluated methods as well as the two historical defaults.
    nested_methods = {
        method_dir.name
        for sequence_dir in sequence_dirs
        for method_dir in sequence_dir.iterdir()
        if method_dir.is_dir() and (method_dir / "eval_metrics.json").is_file()
    }
    ordered_nested_methods = [
        *[name for name in LEGACY_METHOD_DIRS if name in nested_methods],
        *sorted(nested_methods.difference(LEGACY_METHOD_DIRS)),
    ]
    for method_name in ordered_nested_methods:
        method_paths[method_name] = Path(method_name)

    return method_paths


def load_method_scores(exp_root, method_path, metric_group, metric_keys):
    scores = {}

    if not exp_root.is_dir():
        return {seq: None for seq in SEQUENCES}

    for seq in SEQUENCES:
        seq_dir = find_sequence_dir(exp_root, seq)

        if seq_dir is None:
            scores[seq] = None
            continue

        metrics_path = seq_dir / method_path / "eval_metrics.json"
        if not metrics_path.is_file():
            scores[seq] = None
            continue

        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics_data = json.load(handle)

        try:
            scores[seq] = tuple(
                float(metrics_data[metric_group][key]) for key in metric_keys
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid metrics in {metrics_path}: {error}") from error

    return scores


def build_method_reports(exp_root, method_paths=None):
    if method_paths is None:
        method_paths = discover_method_paths(exp_root)

    pose_reports = OrderedDict()
    recon_reports = OrderedDict()

    for method_name, method_path in method_paths.items():
        pose_reports[method_name] = load_method_scores(
            exp_root, method_path, "trajectory", POSE_METRIC_KEYS
        )
        recon_reports[method_name] = load_method_scores(
            exp_root, method_path, "pcd_after_icp", RECON_METRIC_KEYS
        )

    return pose_reports, recon_reports


def discover_model_dirs(exp_root):
    """Discover ``<model>/<sample>/eval_metrics.json`` benchmark outputs."""
    model_dirs = {}
    for model_dir in sorted(path for path in exp_root.iterdir() if path.is_dir()):
        if any(model_dir.glob("*/eval_metrics.json")):
            model_dirs[model_dir.name] = model_dir

    ordered_names = [name for name in MODEL_ORDER if name in model_dirs]
    ordered_names.extend(sorted(set(model_dirs).difference(ordered_names)))
    return OrderedDict((name, model_dirs[name]) for name in ordered_names)


def load_model_reports(exp_root):
    """Load every model and sample from a multi-model experiment directory."""
    model_dirs = discover_model_dirs(exp_root)
    if not model_dirs:
        raise ValueError(
            f"No <model>/<sample>/eval_metrics.json files found in: {exp_root}"
        )

    sample_names = sorted({
        metrics_path.parent.name
        for model_dir in model_dirs.values()
        for metrics_path in model_dir.glob("*/eval_metrics.json")
    })
    pose_reports = OrderedDict()
    recon_reports = OrderedDict()

    for model_name, model_dir in model_dirs.items():
        pose_scores = {}
        recon_scores = {}
        for sample_name in sample_names:
            metrics_path = model_dir / sample_name / "eval_metrics.json"
            if not metrics_path.is_file():
                pose_scores[sample_name] = None
                recon_scores[sample_name] = None
                continue

            trajectory, reconstruction = load_plot_values(metrics_path)
            pose_scores[sample_name] = tuple(trajectory)
            recon_scores[sample_name] = tuple(reconstruction)

        pose_reports[model_name] = pose_scores
        recon_reports[model_name] = recon_scores

    return sample_names, pose_reports, recon_reports


def print_four_table_experiment(waymo_root, nuscenes_root):
    """Print pose and reconstruction tables for both benchmark datasets."""
    global SEQUENCES

    datasets = (
        ("WAYMO", waymo_root),
        ("NUSCENES", nuscenes_root),
    )
    table_number = 1
    for dataset_name, exp_root in datasets:
        sample_names, pose_report, recon_report = load_model_reports(exp_root)
        SEQUENCES = sample_names
        col_widths = get_shared_col_widths(pose_report, recon_report)

        print(f"\nDataset: {dataset_name.lower()}")
        print(f"Experiment root: {exp_root}")
        print_table(
            title=f"TABLE {table_number}: {dataset_name} — 3D Pose",
            report=pose_report,
            metrics=POSE_METRICS,
            col_widths=col_widths,
        )
        table_number += 1
        print_table(
            title=f"TABLE {table_number}: {dataset_name} — 3D Reconstruction",
            report=recon_report,
            metrics=RECON_METRICS,
            col_widths=col_widths,
        )
        table_number += 1


BASE_POSE_REPORT = OrderedDict([
    ("VGGT-Long", {
        "163453191685903": (1.85, 0.36, 0.54),
        "183829460855609": (0.28, 0.20, 0.50),
        "315615587265462": (1.59, 0.38, 0.78),
        "346181117917711": (1.45, 0.40, 0.89),
        "405841035328651": (1.41, 0.31, 0.66),
        "520018670674820": (2.76, 0.38, 1.07),
        "610454533463565": (0.55, 0.24, 0.56),
    }),
    ("VGGT-SLAM", {
        "163453191685903": (12.45, 4.16, 4.39),
        "183829460855609": (1.04, 0.97, 3.84),
        "315615587265462": (13.18, 4.01, 4.79),
        "346181117917711": (16.35, 11.16, 17.32),
        "405841035328651": (7.04, 3.88, 10.36),
        "520018670674820": (34.75, 13.72, 31.05),
        "610454533463565": (0.64, 0.60, 4.58),
    }),
    ("TALO", {
        "163453191685903": (1.37, 0.32, 0.15),
        "183829460855609": (0.10, 0.07, 0.08),
        "315615587265462": (0.63, 0.23, 0.13),
        "346181117917711": (2.30, 0.68, 0.14),
        "405841035328651": (0.91, 0.19, 0.13),
        "520018670674820": (2.21, 0.40, 0.25),
        "610454533463565": (0.10, 0.07, 0.08),
    }),
    # ("Our-wo-calib", {
    #     "163453191685903": (1.240905, 0.497189, 0.336656),
    #     "183829460855609": (0.210614, 0.165359, 0.133650),
    #     "315615587265462": (0.608645, 0.435550, 0.321853),
    #     "346181117917711": (2.410756, 0.831917, 0.670198),
    #     "405841035328651": (0.420245, 0.156432, 0.298176),
    #     "520018670674820": (2.639140, 0.787732, 0.424908),
    #     "610454533463565": (0.385489, 0.201267, 0.270244),
    # }),
    # ("Our-w-calib", {
    #     "163453191685903": (1.154261, 0.487115, 1.688339),
    #     "183829460855609": (0.169733, 0.141528, 0.377477),
    #     "315615587265462": (0.671151, 0.409599, 0.908317),
    #     "346181117917711": (3.179003, 1.982880, 1.259192),
    #     "405841035328651": (0.421123, 0.214367, 0.626321),
    #     "520018670674820": (2.882332, 0.871182, 1.084671),
    #     "610454533463565": (0.297393, 0.248502, 0.811307),
    # }),
])


def build_pose_report(method_pose_reports, include_baselines=True):
    report = OrderedDict(BASE_POSE_REPORT if include_baselines else ())
    report.update(method_pose_reports)
    return report


BASE_RECON_REPORT = OrderedDict([
    ("VGGT-Long", {
        "163453191685903": (0.62, 0.84, 0.73),
        "183829460855609": (0.26, 0.71, 0.49),
        "315615587265462": (0.76, 0.78, 0.77),
        "346181117917711": (0.85, 1.40, 1.13),
        "405841035328651": (0.55, 0.80, 0.68),
        "520018670674820": (0.89, 0.99, 0.94),
        "610454533463565": (0.56, 0.48, 0.52),
    }),
    ("VGGT-SLAM", {
        "163453191685903": (3.87, 6.50, 5.18),
        "183829460855609": (5.04, 6.44, 5.74),
        "315615587265462": (9.06, 8.67, 8.87),
        "346181117917711": (9.46, 9.39, 9.43),
        "405841035328651": (7.37, 8.24, 7.80),
        "520018670674820": (5.22, 9.24, 7.23),
        "610454533463565": (5.12, 3.66, 4.39),
    }),
    ("TALO", {
        "163453191685903": (0.46, 0.58, 0.52),
        "183829460855609": (0.18, 0.82, 0.50),
        "315615587265462": (0.48, 0.63, 0.56),
        "346181117917711": (0.61, 1.28, 0.94),
        "405841035328651": (0.37, 0.68, 0.52),
        "520018670674820": (0.74, 1.06, 0.90),
        "610454533463565": (0.35, 0.40, 0.37),
    }),
    # ("Our-wo-calib", {
    #     "163453191685903": (0.439328, 0.566896, 0.503112),
    #     "183829460855609": (0.126764, 0.722158, 0.424461),
    #     "315615587265462": (0.588541, 0.961829, 0.775185),
    #     "346181117917711": (1.112558, 1.402894, 1.257726),
    #     "405841035328651": (0.250232, 0.583534, 0.416883),
    #     "520018670674820": (0.487591, 0.814390, 0.650990),
    #     "610454533463565": (0.312565, 0.390705, 0.351635),
    # }),
    # ("Our-w-calib", {
    #     "163453191685903": (0.443710, 0.504417, 0.474063),
    #     "183829460855609": (0.139449, 0.723781, 0.431615),
    #     "315615587265462": (0.572571, 0.871787, 0.722179),
    #     "346181117917711": (1.187141, 1.311461, 1.249301),
    #     "405841035328651": (0.260871, 0.552677, 0.406774),
    #     "520018670674820": (0.506631, 0.660668, 0.583649),
    #     "610454533463565": (0.304398, 0.328781, 0.316590),
    # }),
])


def build_recon_report(method_recon_reports, include_baselines=True):
    report = OrderedDict(BASE_RECON_REPORT if include_baselines else ())
    report.update(method_recon_reports)
    return report


def compute_avg(scores, metrics):
    avg_values = []

    for metric_idx in range(len(metrics)):
        values = [
            scores.get(seq)[metric_idx]
            for seq in SEQUENCES
            if scores.get(seq) is not None
        ]
        avg_values.append(sum(values) / len(values) if values else None)

    return tuple(avg_values)


def build_rows(report, metrics):
    rows = []

    for method_name, scores in report.items():
        row = [method_name]

        for seq in SEQUENCES:
            values = scores.get(seq)
            if values is None:
                row.extend([None] * len(metrics))
            else:
                row.extend(values)

        avg_values = compute_avg(scores, metrics)
        row.extend(avg_values)

        rows.append(row)

    return rows


def format_value(value):
    if value is None:
        return "-"
    return f"{value:.2f}"


def visible_len(text):
    return len(ANSI_RE.sub("", str(text)))


def pad_visible(text, width):
    text = str(text)
    return text + " " * max(width - visible_len(text), 0)


def colorize(text, enabled):
    if not enabled:
        return text

    return f"\033[1;32m{text}\033[0m"


def get_best_value_indices(rows):
    best_indices = {}

    for col_idx in range(1, len(rows[0])):
        values = [row[col_idx] for row in rows if row[col_idx] is not None]
        if not values:
            best_indices[col_idx] = set()
            continue

        best_value = min(values)
        best_indices[col_idx] = {
            row_idx
            for row_idx, row in enumerate(rows)
            if row[col_idx] == best_value
        }

    return best_indices


def get_shared_col_widths(pose_report, recon_report):
    group_names = SEQUENCES + ["Avg."]
    num_cols = 1 + len(group_names) * 3

    pose_rows = build_rows(pose_report, POSE_METRICS)
    recon_rows = build_rows(recon_report, RECON_METRICS)
    all_rows = pose_rows + recon_rows

    col_widths = [0] * num_cols

    col_widths[0] = max(
        len("Method"),
        max(len(row[0]) for row in all_rows),
    )

    for row in all_rows:
        for col_idx, value in enumerate(row):
            if col_idx == 0:
                col_widths[col_idx] = max(col_widths[col_idx], len(str(value)))
            else:
                col_widths[col_idx] = max(col_widths[col_idx], len(format_value(value)))

    for group_idx, _ in enumerate(group_names):
        for metric_idx in range(3):
            col_idx = 1 + group_idx * 3 + metric_idx

            metric_width = max(
                len(POSE_METRICS[metric_idx]),
                len(RECON_METRICS[metric_idx]),
            )

            col_widths[col_idx] = max(col_widths[col_idx], metric_width)

    # Make each sample-ID group wide enough for the ID text
    for group_idx, group_name in enumerate(group_names):
        start_col = 1 + group_idx * 3

        group_width = sum(col_widths[start_col:start_col + 3])
        group_width += 3 * 2

        if len(group_name) > group_width:
            extra = len(group_name) - group_width
            add_each = extra // 3
            remainder = extra % 3

            for metric_idx in range(3):
                col_widths[start_col + metric_idx] += add_each

            for metric_idx in range(remainder):
                col_widths[start_col + metric_idx] += 1

    return col_widths


def print_table(title, report, metrics, col_widths):
    group_names = SEQUENCES + ["Avg."]
    rows = build_rows(report, metrics)
    best_indices = get_best_value_indices(rows)
    use_color = True

    def separator():
        return "+-" + "-+-".join("-" * w for w in col_widths) + "-+"

    def row_line(values):
        return "| " + " | ".join(
            pad_visible(values[i], col_widths[i])
            for i in range(len(values))
        ) + " |"

    def header_group_line():
        line = "| "
        line += "Method".ljust(col_widths[0]) + " | "

        start_col = 1

        for group_name in group_names:
            group_width = sum(col_widths[start_col:start_col + 3])
            group_width += 3 * 2

            line += str(group_name).center(group_width) + " | "
            start_col += 3

        return line

    header_metrics = [""]
    for _ in group_names:
        header_metrics.extend(metrics)

    print("\n" + title)
    print(separator())
    print(header_group_line())
    print(row_line(header_metrics))
    print(separator())

    for row_idx, row in enumerate(rows):
        rendered_row = [row[0]]

        for col_idx, value in enumerate(row[1:], start=1):
            rendered_value = format_value(value)
            rendered_row.append(colorize(rendered_value, use_color and row_idx in best_indices[col_idx]))

        print(row_line(rendered_row))

    print(separator())


def load_plot_values(metrics_path):
    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics_data = json.load(handle)

    try:
        trajectory = [float(metrics_data["trajectory"][key]) for key in POSE_METRIC_KEYS]
        reconstruction = [
            float(metrics_data["pcd_after_icp"][key]) for key in RECON_METRIC_KEYS
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid metrics in {metrics_path}: {error}") from error

    values = trajectory + reconstruction
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Metrics must be finite numbers: {metrics_path}")

    return trajectory, reconstruction


def plot_comparison_values(method_values, title, output_path):
    """Render trajectory and reconstruction values as two grouped bar charts."""
    # Import lazily so printing tables still works in environments without plotting.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    method_names = list(method_values)
    colors = plt.get_cmap("tab10").colors
    width = 0.8 / len(method_names)
    x = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)

    panels = (
        ("Trajectory", POSE_METRIC_KEYS, 0),
        ("3D Reconstruction", RECON_METRIC_KEYS, 1),
    )
    for axis, (panel_title, metric_names, value_index) in zip(axes, panels):
        all_panel_values = []
        for method_index, method in enumerate(method_names):
            values = method_values[method][value_index]
            all_panel_values.extend(values)
            offset = (method_index - (len(method_names) - 1) / 2) * width
            bars = axis.bar(
                x + offset,
                values,
                width,
                label=method,
                color=colors[method_index % len(colors)],
            )
            for bar, value in zip(bars, values):
                axis.annotate(
                    f"{value:.4f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=20,
                )

        max_value = max(all_panel_values, default=1.0)
        axis.set_ylim(0, max_value * 1.22 if max_value > 0 else 1.0)
        axis.set_title(panel_title, fontsize=13, fontweight="bold")
        axis.set_xticks(x, metric_names)
        axis.set_ylabel("Error (lower is better)")
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.legend()

    fig.suptitle(title, fontsize=14)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sample_comparison(
    sample_dir, output_name=PLOT_FILENAME, method_paths=None
):
    """Create one PNG containing trajectory and reconstruction bar charts."""
    if method_paths is None:
        method_paths = OrderedDict(
            (method, Path(method)) for method in LEGACY_METHOD_DIRS
        )

    metrics_paths = {
        method: sample_dir / method_path / "eval_metrics.json"
        for method, method_path in method_paths.items()
    }
    missing = [method for method, path in metrics_paths.items() if not path.is_file()]
    if missing:
        return None, f"missing {', '.join(missing)}"

    method_values = {
        method: load_plot_values(path) for method, path in metrics_paths.items()
    }
    output_path = sample_dir / "compare" / output_name
    plot_comparison_values(
        method_values,
        f"Method results — {sample_dir.name}",
        output_path,
    )
    return output_path, None


def generate_comparison_plots(
    exp_root, output_name=PLOT_FILENAME, method_paths=None
):
    if method_paths is None:
        method_paths = discover_method_paths(exp_root)

    results = []
    for sample_dir in sorted(child for child in exp_root.iterdir() if child.is_dir()):
        # Ignore unrelated directories while still reporting partially evaluated samples.
        if not any(
            (sample_dir / method_path / "eval_metrics.json").is_file()
            for method_path in method_paths.values()
        ):
            continue
        results.append(
            (
                sample_dir,
                *plot_sample_comparison(
                    sample_dir, output_name=output_name, method_paths=method_paths
                ),
            )
        )
    return results


def plot_average_comparison(
    exp_root, output_name=PLOT_FILENAME, method_paths=None
):
    """Average every metric over samples that contain results for both methods."""
    if method_paths is None:
        method_paths = discover_method_paths(exp_root)

    sample_values = []
    for sample_dir in sorted(child for child in exp_root.iterdir() if child.is_dir()):
        metrics_paths = {
            method: sample_dir / method_path / "eval_metrics.json"
            for method, method_path in method_paths.items()
        }
        if not all(path.is_file() for path in metrics_paths.values()):
            continue
        sample_values.append(
            {
                method: load_plot_values(path) for method, path in metrics_paths.items()
            }
        )

    if not sample_values:
        return None, "no sample contains metrics for both methods"

    averages = {}
    for method in method_paths:
        group_averages = []
        for group_index in range(2):
            group_averages.append([
                sum(sample[method][group_index][metric_index] for sample in sample_values)
                / len(sample_values)
                for metric_index in range(3)
            ])
        averages[method] = tuple(group_averages)

    output_path = exp_root / output_name
    plot_comparison_values(
        averages,
        f"Average method results — {len(sample_values)} datasets",
        output_path,
    )
    return output_path, None


def parse_args():
    parser = argparse.ArgumentParser(description="Print Waymo or nuScenes report tables.")
    parser.add_argument(
        "--exp",
        default=DEFAULT_EXP_NAME,
        help=(
            "Experiment name present under both dataset roots (for example "
            "reproduce-b727909), an experiment path, or a directory name "
            "under exps/waymo-multiview/."
        ),
    )
    parser.add_argument(
        "--exp_root",
        type=Path,
        default=None,
        help="Experiment root containing one subdirectory per sequence/scene.",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Only print the report tables; do not create comparison PNG files.",
    )
    parser.add_argument(
        "--plot_filename",
        default=PLOT_FILENAME,
        help=f"Filename written inside each sample's compare/ directory (default: {PLOT_FILENAME}).",
    )
    return parser.parse_args()


def main():
    global SEQUENCES

    args = parse_args()
    exp_arg = Path(args.exp).expanduser()

    # Multi-model benchmark layout:
    #   exps/{waymo,nuscenes}-multiview/<experiment>/<model>/<sample>/eval_metrics.json
    # A short experiment name prints both datasets together as four tables.
    if not args.exp_root and not exp_arg.is_absolute() and not exp_arg.is_dir():
        waymo_root = (EXPS_ROOT / "waymo-multiview" / exp_arg).resolve()
        nuscenes_root = (EXPS_ROOT / "nuscenes-multiview" / exp_arg).resolve()
        if waymo_root.is_dir() and discover_model_dirs(waymo_root):
            if not nuscenes_root.is_dir() or not discover_model_dirs(nuscenes_root):
                raise SystemExit(
                    "A multi-model Waymo experiment was found, but its NuScenes "
                    f"counterpart is missing or incomplete: {nuscenes_root}"
                )
            print(f"Experiment: {exp_arg}")
            print_four_table_experiment(waymo_root, nuscenes_root)
            return

    if args.exp_root:
        exp_root = args.exp_root.expanduser().resolve()
    else:
        if exp_arg.is_absolute() or exp_arg.is_dir():
            exp_root = exp_arg.resolve()
        else:
            exp_root = (EXP_BASE_ROOT / exp_arg).resolve()

    if not exp_root.is_dir():
        raise SystemExit(f"Experiment directory not found: {exp_root}")

    dataset = (
        "nuscenes"
        if "nuscenes-multiview" in exp_root.parts
        else "waymo"
    )

    evaluated_samples = [
        child.name
        for child in sorted(exp_root.iterdir())
        if child.is_dir()
        and (
            (child / "eval_metrics.json").is_file()
            or any(
                candidate.is_dir()
                and (candidate / "eval_metrics.json").is_file()
                for candidate in child.iterdir()
            )
        )
    ]
    if not evaluated_samples:
        raise SystemExit(f"No evaluated samples found in: {exp_root}")
    SEQUENCES = (
        evaluated_samples
        if dataset == "nuscenes"
        else [sample[:15] for sample in evaluated_samples]
    )

    method_paths = discover_method_paths(exp_root)
    if not method_paths:
        raise SystemExit(f"No eval_metrics.json files found in: {exp_root}")

    method_pose_reports, method_recon_reports = build_method_reports(
        exp_root, method_paths
    )
    include_baselines = dataset == "waymo"
    pose_report = build_pose_report(method_pose_reports, include_baselines)
    recon_report = build_recon_report(method_recon_reports, include_baselines)
    shared_col_widths = get_shared_col_widths(pose_report, recon_report)
    print(f"Dataset: {dataset}")
    print(f"OUR exp root: {exp_root}")

    print_table(
        title="TABLE 1: Pose / Trajectory Error Report",
        report=pose_report,
        metrics=POSE_METRICS,
        col_widths=shared_col_widths,
    )

    print_table(
        title="TABLE 2: Reconstruction Error Report",
        report=recon_report,
        metrics=RECON_METRICS,
        col_widths=shared_col_widths,
    )

    if not args.no_plots:
        print("\nComparison plots:")
        for sample_dir, output_path, reason in generate_comparison_plots(
            exp_root,
            output_name=args.plot_filename,
            method_paths=method_paths,
        ):
            if output_path is None:
                print(f"  SKIP {sample_dir.name}: {reason}")
            else:
                print(f"  {output_path}")

        average_path, reason = plot_average_comparison(
            exp_root,
            output_name=args.plot_filename,
            method_paths=method_paths,
        )
        if average_path is None:
            print(f"  SKIP average: {reason}")
        else:
            print(f"  Average: {average_path}")


if __name__ == "__main__":
    main()
