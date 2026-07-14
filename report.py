# -*- coding: utf-8 -*-
import argparse
from collections import OrderedDict
import json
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
DEFAULT_EXP_NAME = "2026-06-23-22-53-49"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def zero_scores(metrics):
    return {seq: tuple([0.0] * len(metrics)) for seq in SEQUENCES}


def load_our_scores(exp_root, metric_group, metric_keys):
    scores = {}

    if not exp_root.is_dir():
        return {seq: None for seq in SEQUENCES}

    for seq in SEQUENCES:
        seq_dir = next(
            (
                child
                for child in exp_root.iterdir()
                if child.is_dir() and child.name.startswith(seq)
            ),
            None,
        )

        if seq_dir is None:
            scores[seq] = None
            continue

        metrics_path = find_eval_metrics_path(seq_dir)
        if not metrics_path.is_file():
            scores[seq] = None
            continue

        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics_data = json.load(handle)

        scores[seq] = tuple(metrics_data[metric_group][key] for key in metric_keys)

    return scores


def find_eval_metrics_path(seq_dir):
    candidates = [
        seq_dir / "eval_metrics.json",
        seq_dir / "optimize" / "eval_metrics.json",
    ]

    for path in candidates:
        if path.is_file():
            return path

    return candidates[0]


def build_our_reports(exp_root):
    return (
        load_our_scores(exp_root, "trajectory", POSE_METRIC_KEYS),
        load_our_scores(exp_root, "pcd_after_icp", RECON_METRIC_KEYS),
    )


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


def build_pose_report(our_pose_report):
    report = OrderedDict(BASE_POSE_REPORT)
    report["OUR"] = our_pose_report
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


def build_recon_report(our_recon_report):
    report = OrderedDict(BASE_RECON_REPORT)
    report["OUR"] = our_recon_report
    return report


def compute_avg(scores, metrics):
    avg_values = []

    for metric_idx in range(len(metrics)):
        values = [
            scores[seq][metric_idx]
            for seq in SEQUENCES
            if scores[seq] is not None
        ]
        avg_values.append(sum(values) / len(values) if values else None)

    return tuple(avg_values)


def build_rows(report, metrics):
    rows = []

    for method_name, scores in report.items():
        row = [method_name]

        for seq in SEQUENCES:
            values = scores[seq]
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


def parse_args():
    parser = argparse.ArgumentParser(description="Print Waymo report tables.")
    parser.add_argument(
        "--exp",
        default=DEFAULT_EXP_NAME,
        help="Experiment directory name under exps/waymo-multiview/",
    )
    parser.add_argument(
        "--exp_root",
        type=Path,
        default=None,
        help="Experiment root containing one subdirectory per Waymo sequence.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    exp_root = args.exp_root.expanduser().resolve() if args.exp_root else EXP_BASE_ROOT / args.exp
    if not exp_root.is_dir():
        raise SystemExit(f"Experiment directory not found: {exp_root}")

    our_pose_report, our_recon_report = build_our_reports(exp_root)
    pose_report = build_pose_report(our_pose_report)
    recon_report = build_recon_report(our_recon_report)
    shared_col_widths = get_shared_col_widths(pose_report, recon_report)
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


if __name__ == "__main__":
    main()
