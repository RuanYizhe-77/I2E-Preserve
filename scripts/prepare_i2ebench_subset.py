#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.i2ebench import load_i2ebench_records
from src.utils.io import relative_to_project, slugify, write_jsonl
from src.utils.logging import setup_script_logging

DEFAULT_SELECTED_DIMS = [
    "ColorAlteration",
    "ObjectRemoval",
    "Replacement",
    "BGReplacement",
    "StyleAlteration",
]


def parse_dims(value: str | None) -> list[str] | None:
    if not value:
        return None
    dims = [item.strip() for item in value.split(",") if item.strip()]
    return dims or None


def make_subset(root: Path, num_samples: int, dimensions: list[str] | None = None) -> list[dict]:
    records = load_i2ebench_records(root, dimensions=dimensions)
    subset: list[dict] = []
    skipped_missing_image = 0
    skipped_missing_instruction = 0
    for record in records:
        if not record.image_path.exists():
            skipped_missing_image += 1
            print(f"WARNING: skipping missing image: {record.image_path}")
            continue
        if not record.instruction:
            skipped_missing_instruction += 1
            print(f"WARNING: skipping record without instruction: {record.sample_id} {record.image_path}")
            continue
        output_stem = f"{slugify(record.dimension or 'i2ebench')}_{slugify(record.sample_id)}"
        subset.append(
            {
                "sample_id": record.sample_id,
                "image_path": relative_to_project(record.image_path),
                "instruction": record.instruction,
                "dimension": record.dimension,
                "category": record.category,
                "output_filename": f"{output_stem}.png",
            }
        )
        if len(subset) >= num_samples:
            break

    print(f"Candidate records: {len(records)}")
    print(f"Selected records: {len(subset)}")
    print(f"Skipped missing images: {skipped_missing_image}")
    print(f"Skipped missing instructions: {skipped_missing_instruction}")
    if len(subset) < num_samples:
        print(f"WARNING: requested {num_samples} samples but only prepared {len(subset)}")
    return subset


def write_subset(root: Path, out: Path, num_samples: int, dimensions: list[str] | None = None) -> int:
    subset = make_subset(root=root, num_samples=num_samples, dimensions=dimensions)
    count = write_jsonl(out, subset)
    print(f"Wrote {count} records to {out}")
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare small I2EBench JSONL subsets.")
    parser.add_argument("--root", default="data/i2ebench", help="Dataset root.")
    parser.add_argument("--num_samples", type=int, default=20, help="Number of samples for --out.")
    parser.add_argument("--out", default=None, help="Output JSONL path.")
    parser.add_argument("--dimensions", default=None, help="Comma-separated dimensions to include.")
    parser.add_argument(
        "--selected-dimensions",
        default=",".join(DEFAULT_SELECTED_DIMS),
        help="Comma-separated dimensions for i2ebench_selected_dims_100.jsonl.",
    )
    parser.add_argument("--make-defaults", action="store_true", help="Create all Step 1 subset files.")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "prepare_i2ebench_subset.log")
    root = (PROJECT_ROOT / args.root).resolve() if not Path(args.root).is_absolute() else Path(args.root)
    dimensions = parse_dims(args.dimensions)

    if args.make_defaults:
        subset_dir = PROJECT_ROOT / "data" / "i2ebench" / "subsets"
        write_subset(root, subset_dir / "i2ebench_20.jsonl", 20)
        write_subset(root, subset_dir / "i2ebench_100.jsonl", 100)
        write_subset(
            root,
            subset_dir / "i2ebench_selected_dims_100.jsonl",
            100,
            dimensions=parse_dims(args.selected_dimensions),
        )
        return 0

    out = Path(args.out) if args.out else PROJECT_ROOT / "data" / "i2ebench" / "subsets" / f"i2ebench_{args.num_samples}.jsonl"
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    count = write_subset(root, out, args.num_samples, dimensions=dimensions)
    return 0 if count > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
