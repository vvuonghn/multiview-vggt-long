#!/usr/bin/env python3
"""Remove benchmark artifacts while retaining selected metrics JSON files."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--metrics-name",
        action="append",
        dest="metrics_names",
        help="JSON filename to retain; may be repeated (default: eval_metrics.json)",
    )
    args = parser.parse_args()

    directory = args.directory.resolve()
    metrics = [
        directory / name
        for name in (args.metrics_names or ["eval_metrics.json"])
    ]
    if not directory.is_dir():
        raise SystemExit(f"output directory not found: {directory}")
    missing = [path for path in metrics if not path.is_file()]
    if missing:
        raise SystemExit(
            "refusing to prune without metrics: "
            + ", ".join(str(path) for path in missing)
        )
    if directory == Path(directory.anchor) or directory == Path.cwd().resolve():
        raise SystemExit(f"refusing to prune unsafe directory: {directory}")

    retained = set(metrics)
    for child in directory.iterdir():
        if child in retained:
            continue
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)

    print("Retained only " + ", ".join(str(path) for path in metrics))


if __name__ == "__main__":
    main()
