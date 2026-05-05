#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import resolve_path
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize local metric CSV files.")
    parser.add_argument("--metrics", nargs="*", default=None)
    parser.add_argument("--out-dir", default="outputs/metrics")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "summarize_results.log")
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required for summarization.") from exc

    if args.metrics:
        metric_paths = [resolve_path(path) for path in args.metrics]
    else:
        metric_paths = [
            path
            for path in resolve_path(args.out_dir).glob("*.csv")
            if not path.name.endswith("_summary.csv") and "category_summary" not in path.name
        ]
    frames = []
    for path in metric_paths:
        if path.exists():
            frame = pd.read_csv(path)
            frame["source_csv"] = path.name
            frames.append(frame)
    if not frames:
        print("No metric CSVs found.")
        return 2

    data = pd.concat(frames, ignore_index=True)
    metric_cols = [
        "instruction_alignment",
        "clip_image_similarity",
        "ssim",
        "lpips_distance",
        "source_preservation",
        "change_magnitude",
        "change_balance",
        "composite_score",
    ]
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = data.groupby("method", dropna=False)[metric_cols].mean(numeric_only=True).reset_index()
    counts = data.groupby("method", dropna=False).size().reset_index(name="num_samples")
    summary = counts.merge(summary, on="method", how="left")
    category = (
        data.groupby(["method", "edit_type", "dimension", "category"], dropna=False)[metric_cols]
        .mean(numeric_only=True)
        .reset_index()
    )
    category_counts = (
        data.groupby(["method", "edit_type", "dimension", "category"], dropna=False)
        .size()
        .reset_index(name="num_samples")
    )
    category = category_counts.merge(category, on=["method", "edit_type", "dimension", "category"], how="left")

    summary_path = out_dir / "summary.csv"
    category_path = out_dir / "category_summary.csv"
    md_path = out_dir / "ablation_summary.md"
    summary.to_csv(summary_path, index=False)
    category.to_csv(category_path, index=False)
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# I2E-Preserve Local Proxy Summary\n\n")
        handle.write("These are local proxy metrics, not official I2EBench scores.\n\n")
        columns = list(summary.columns)
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for _, row in summary.iterrows():
            values = []
            for column in columns:
                value = row[column]
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            handle.write("| " + " | ".join(values) + " |\n")

    print(f"Summary: {summary_path}")
    print(f"Category summary: {category_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
