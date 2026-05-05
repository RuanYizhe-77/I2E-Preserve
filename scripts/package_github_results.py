#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import resolve_path


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt_float(value: str | float | None) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def copy_asset(src: Path, assets_dir: Path) -> str | None:
    if not src.exists():
        print(f"WARNING: missing asset: {src}")
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    dst = assets_dir / src.name
    shutil.copy2(src, dst)
    return f"../assets/results/{dst.name}"


def markdown_table(rows: list[dict[str, str]], columns: list[str]) -> str:
    if not rows:
        return "_No rows available yet._\n"
    out = []
    out.append("| " + " | ".join(columns) + " |")
    out.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col, "")
            if col == "num_samples":
                try:
                    value = str(int(float(value)))
                except (TypeError, ValueError):
                    value = str(value)
            elif col != "method":
                value = fmt_float(value)
            values.append(value)
        out.append("| " + " | ".join(values) + " |")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Package lightweight result artifacts for the GitHub README/docs.")
    parser.add_argument("--summary", default="outputs/lora_reports/step2_step3_comparison.csv")
    parser.add_argument("--category", default="outputs/lora_reports/category_comparison.csv")
    parser.add_argument("--training-summary", default="outputs/lora_checkpoints/ip2p_lora_r8/parameter_summary.json")
    parser.add_argument("--loss-csv", default="outputs/lora_checkpoints/ip2p_lora_r8/training_loss.csv")
    parser.add_argument("--grids", nargs="*", default=[])
    parser.add_argument("--out", default="docs/results.md")
    parser.add_argument("--assets-dir", default="assets/results")
    args = parser.parse_args()

    out_path = resolve_path(args.out)
    assets_dir = resolve_path(args.assets_dir)
    summary_path = resolve_path(args.summary)
    category_path = resolve_path(args.category)
    train_summary_path = resolve_path(args.training_summary)
    loss_csv_path = resolve_path(args.loss_csv)

    summary_rows = read_csv_rows(summary_path)
    category_rows = read_csv_rows(category_path)
    grid_links = []
    for grid in args.grids:
        copied = copy_asset(resolve_path(grid), assets_dir)
        if copied:
            grid_links.append(copied)

    train_summary = {}
    if train_summary_path.exists():
        try:
            train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            train_summary = {}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("# I2E-Preserve Results\n\n")
        handle.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        handle.write("These results are local proxy measurements and qualitative samples. They are intended for engineering comparison, not as official I2EBench leaderboard claims.\n\n")
        handle.write("The 100-sample subset used here is `BGReplacement` / `Scenery` only because it is the first 100 records from the prepared default subset. Broader dimension-wise claims require the selected-dimensions subset or the full benchmark.\n\n")

        handle.write("## Compared Methods\n\n")
        handle.write("- `ip2p_baseline`: one fixed-guidance InstructPix2Pix output.\n")
        handle.write("- `i2e_preserve`: adaptive guidance plus preservation-aware candidate reranking.\n")
        handle.write("- `ip2p_lora_fixed`: MagicBrush-trained LoRA adapter with fixed guidance.\n")
        handle.write("- `ip2p_lora_rerank`: LoRA adapter plus the Step 2 reranking strategy.\n\n")

        handle.write("## Metric Summary\n\n")
        handle.write(markdown_table(summary_rows, [
            "method",
            "num_samples",
            "instruction_alignment",
            "source_preservation",
            "ssim",
            "change_magnitude",
            "change_balance",
            "composite_score",
        ]))
        handle.write("\n")

        handle.write("## Category Summary\n\n")
        if category_rows:
            category_cols = [col for col in category_rows[0].keys() if col in {
                "method",
                "dimension",
                "category",
                "num_samples",
                "instruction_alignment",
                "source_preservation",
                "ssim",
                "change_magnitude",
                "composite_score",
            }]
            handle.write(markdown_table(category_rows[:40], category_cols))
        else:
            handle.write("_No category summary available yet._\n")
        handle.write("\n")

        handle.write("## Qualitative Grids\n\n")
        if grid_links:
            for link in grid_links:
                handle.write(f"![Qualitative comparison]({link})\n\n")
        else:
            handle.write("_No copied grids available yet._\n\n")

        handle.write("## LoRA Training Snapshot\n\n")
        if train_summary:
            trainable = train_summary.get("trainable_parameters", train_summary.get("trainable", "unknown"))
            total = train_summary.get("total_parameters", train_summary.get("total", "unknown"))
            fraction = train_summary.get("trainable_fraction", train_summary.get("trainable_percent", "unknown"))
            handle.write(f"- Trainable parameters: `{trainable}`\n")
            handle.write(f"- Total parameters: `{total}`\n")
            handle.write(f"- Trainable fraction: `{fraction}`\n")
        else:
            handle.write("- Training summary was not found when this page was generated.\n")
        handle.write(f"- Loss log: `{loss_csv_path.relative_to(PROJECT_ROOT) if loss_csv_path.exists() else args.loss_csv}`\n\n")

        handle.write("## Interpretation\n\n")
        handle.write("The most important check is whether the LoRA methods improve the composite proxy score without destroying source preservation. If LoRA improves instruction alignment but sharply reduces preservation, it may be over-editing. If preservation improves but alignment drops, it may be under-editing. The reranked LoRA method is expected to be the most balanced variant when candidate quality is diverse enough.\n\n")

        handle.write("## Official Evaluation\n\n")
        handle.write("For official I2EBench evaluation, export a method directory with `scripts/export_i2ebench_format.py --round-aware` and run the official evaluator from the I2EBench repository. The local metrics here are not leaderboard numbers.\n\n")
        handle.write("For the 100-sample comparison, round-aware evaluator-format exports were generated locally for all four methods under:\n\n")
        handle.write("```text\n")
        handle.write("data/i2ebench/EditBench/EditResult*/BGReplacement/{method_name}/\n")
        handle.write("```\n\n")
        handle.write("Each method has 100 exported images distributed across `EditResult`, `EditResult_2nd`, `EditResult_3nd`, and `EditResult_5nd`. These generated evaluator files are intentionally ignored by Git.\n")

    print(f"Wrote {out_path}")
    print(f"Assets: {assets_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
