#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.i2ebench import (
    discover_dimensions,
    find_editdata_roots,
    find_image_files,
    find_metadata_files,
    load_i2ebench_records,
)
from src.utils.logging import setup_script_logging


def print_tree(root: Path, max_depth: int = 3, max_entries: int = 120) -> None:
    root = root.resolve()
    print(f"Root tree: {root}")
    if not root.exists():
        print("  [missing]")
        return
    count = 0
    for path in sorted(root.rglob("*")):
        if ".git" in path.parts:
            continue
        depth = len(path.relative_to(root).parts)
        if depth > max_depth:
            continue
        indent = "  " * depth
        suffix = "/" if path.is_dir() else ""
        print(f"{indent}{path.name}{suffix}")
        count += 1
        if count >= max_entries:
            print("  ...")
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a local I2EBench download.")
    parser.add_argument("--root", default="data/i2ebench", help="Dataset root.")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "inspect_i2ebench.log")
    root = (PROJECT_ROOT / args.root).resolve() if not Path(args.root).is_absolute() else Path(args.root)

    print_tree(root)
    editdata_roots = find_editdata_roots(root)
    images = find_image_files(root)
    metadata = find_metadata_files(root)
    dimensions = discover_dimensions(root)
    records = load_i2ebench_records(root)

    print("")
    print("Detected dataset components")
    print(f"EditData roots: {len(editdata_roots)}")
    for item in editdata_roots[:10]:
        print(f"  {item}")
    print(f"Image files: {len(images)}")
    print(f"Metadata files: {len(metadata)}")
    for item in metadata[:20]:
        print(f"  {item}")
    print(f"Dimensions/categories: {', '.join(dimensions) if dimensions else 'none detected'}")
    print(f"Parsed samples: {len(records)}")

    with_instruction = sum(1 for record in records if record.instruction)
    print(f"Parsed samples with instructions: {with_instruction}")

    print("")
    print("Example records")
    for record in records[:5]:
        print(f"- sample_id: {record.sample_id}")
        print(f"  image_path: {record.image_path}")
        print(f"  instruction: {record.instruction or '[missing]'}")
        print(f"  dimension/category: {record.dimension or record.category or '[missing]'}")
        print(f"  metadata_path: {record.metadata_path or '[missing]'}")

    if not records:
        print("")
        print("No usable samples were parsed. Confirm that the Google Drive archive is extracted under data/i2ebench/.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
