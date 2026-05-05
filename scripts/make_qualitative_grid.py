#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.methods.candidate_generation import resolve_record_image
from src.utils.io import read_jsonl, resolve_path
from src.utils.image import save_image
from src.utils.logging import setup_script_logging
from src.visualization.grids import image_cell, make_qualitative_grid, text_panel


def load_method_rows(method_dir: Path) -> dict[int, dict]:
    for name in ["selected.jsonl", "predictions.jsonl"]:
        path = method_dir / name
        if path.exists():
            return {int(row["sample_index"]): row for row in read_jsonl(path) if row.get("sample_index") is not None}
    print(f"WARNING: no selected.jsonl or predictions.jsonl in {method_dir}")
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Create qualitative comparison grids.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--out", default="outputs/qualitative_grids/grid.png")
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--start_index", type=int, default=1, help="1-based sample index to start from.")
    parser.add_argument("--indices", default=None, help="Optional comma-separated 1-based sample indices.")
    parser.add_argument("--cell_width", type=int, default=220)
    parser.add_argument("--cell_height", type=int, default=220)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "make_qualitative_grid.log")
    all_records = read_jsonl(resolve_path(args.input))
    if args.indices:
        selected_indices = []
        for part in args.indices.split(","):
            part = part.strip()
            if part:
                selected_indices.append(int(part))
        indexed_records = [(idx, all_records[idx - 1]) for idx in selected_indices if 1 <= idx <= len(all_records)]
    else:
        start = max(1, int(args.start_index))
        stop = min(len(all_records), start + int(args.num_samples) - 1)
        indexed_records = [(idx, all_records[idx - 1]) for idx in range(start, stop + 1)]
    method_dirs = [resolve_path(path) for path in args.methods]
    method_rows = [(path.name, load_method_rows(path)) for path in method_dirs]
    cell_size = (args.cell_width, args.cell_height)

    rows = []
    for sample_index, record in indexed_records:
        source_path = resolve_record_image(record)
        row = [
            image_cell(source_path, cell_size, f"source {sample_index}"),
            text_panel(str(record.get("instruction") or ""), cell_size),
        ]
        for method_name, rows_by_index in method_rows:
            pred = rows_by_index.get(sample_index)
            if pred and pred.get("output_path") and resolve_path(pred["output_path"]).exists():
                row.append(image_cell(resolve_path(pred["output_path"]), cell_size, method_name))
            else:
                row.append(text_panel("missing output", cell_size, method_name))
        rows.append(row)

    grid = make_qualitative_grid(rows)
    out_path = resolve_path(args.out)
    save_image(grid, out_path)
    print(f"Grid: {out_path}")
    print(f"Rows: {len(rows)}")
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
