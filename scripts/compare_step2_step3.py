#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_markdown(summary_csv: Path, category_csv: Path, out_md: Path) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required for comparison reports.") from exc
    summary = pd.read_csv(summary_csv)
    category = pd.read_csv(category_csv) if category_csv.exists() else None
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open("w", encoding="utf-8") as handle:
        handle.write("# Step 2 vs Step 3 Comparison\n\n")
        handle.write("These are local proxy metrics, not official I2EBench scores.\n\n")
        handle.write("## Method Summary\n\n")
        handle.write("| method | n | clip_align | preservation | ssim | change | composite |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for _, row in summary.iterrows():
            handle.write(
                f"| {row['method']} | {int(row['num_samples'])} | "
                f"{row.get('instruction_alignment', float('nan')):.4f} | "
                f"{row.get('source_preservation', float('nan')):.4f} | "
                f"{row.get('ssim', float('nan')):.4f} | "
                f"{row.get('change_magnitude', float('nan')):.4f} | "
                f"{row.get('composite_score', float('nan')):.4f} |\n"
            )
        if category is not None and not category.empty:
            handle.write("\n## Category Summary\n\n")
            handle.write(category.head(30).to_csv(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Step 2 and Step 3 generated outputs.")
    parser.add_argument("--input", default="data/i2ebench/subsets/i2ebench_100.jsonl")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "outputs/ip2p_baseline_20",
            "outputs/i2e_preserve_20",
            "outputs/lora_eval/ip2p_lora_fixed",
            "outputs/lora_eval/ip2p_lora_rerank",
        ],
    )
    parser.add_argument("--out-dir", default="outputs/lora_reports")
    parser.add_argument("--config", default="configs/lora_eval_i2ebench.yaml")
    parser.add_argument("--make-grid", action="store_true")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / "step2_step3_metrics.csv"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate_local_metrics.py"),
        "--input",
        args.input,
        "--methods",
        *args.methods,
        "--out",
        str(metrics_csv),
        "--config",
        args.config,
    ]
    print("Running:", " ".join(cmd))
    status = subprocess.call(cmd, cwd=PROJECT_ROOT)
    if status != 0:
        return status

    summary_csv = metrics_csv.with_name(metrics_csv.stem + "_summary.csv")
    category_csv = metrics_csv.with_name(metrics_csv.stem + "_category_summary.csv")
    final_summary = out_dir / "step2_step3_comparison.csv"
    final_category = out_dir / "category_comparison.csv"
    final_md = out_dir / "comparison.md"
    final_summary.write_bytes(summary_csv.read_bytes())
    final_category.write_bytes(category_csv.read_bytes())
    write_markdown(final_summary, final_category, final_md)
    print(f"Comparison CSV: {final_summary}")
    print(f"Category CSV: {final_category}")
    print(f"Markdown: {final_md}")

    if args.make_grid:
        grid_path = out_dir / "qualitative_grid_step2_step3.png"
        grid_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "make_qualitative_grid.py"),
            "--input",
            args.input,
            "--methods",
            *args.methods,
            "--out",
            str(grid_path),
        ]
        print("Running:", " ".join(grid_cmd))
        subprocess.call(grid_cmd, cwd=PROJECT_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
