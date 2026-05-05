#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.magicbrush import find_magicbrush_files, read_magicbrush_metadata, row_to_magicbrush_record
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect MagicBrush or MagicBrush-style paired editing data.")
    parser.add_argument("--root", default="data/magicbrush")
    parser.add_argument("--split", default="train")
    parser.add_argument("--try-hf", action="store_true", help="Try loading osunlp/MagicBrush via datasets.")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "inspect_magicbrush.log")
    root = (PROJECT_ROOT / args.root).resolve() if not Path(args.root).is_absolute() else Path(args.root)
    print(f"Root: {root}")
    files = find_magicbrush_files(root)
    print(f"Image files: {len(files['images'])}")
    print(f"Metadata files: {len(files['metadata'])}")
    for path in files["metadata"][:20]:
        print(f"  metadata: {path}")

    records = []
    for idx, row in enumerate(read_magicbrush_metadata(root), start=1):
        record = row_to_magicbrush_record(row, root, idx)
        if record:
            records.append(record)

    if not records and args.try_hf:
        try:
            from datasets import load_dataset

            dataset = load_dataset("osunlp/MagicBrush", split=args.split, streaming=True)
            for idx, row in enumerate(dataset, start=1):
                records.append(
                    {
                        "sample_id": f"{row.get('img_id', 'sample')}_{row.get('turn_index', idx)}",
                        "source_image": "HF image object",
                        "target_image": "HF image object",
                        "instruction": row.get("instruction"),
                        "img_id": row.get("img_id"),
                        "turn_id": row.get("turn_index"),
                    }
                )
                if idx >= 5:
                    break
            print("Loaded examples from Hugging Face streaming dataset.")
        except Exception as exc:
            print(f"HF streaming inspection unavailable: {exc}")

    print(f"Training pairs found: {len(records)}")
    print("")
    print("Example records")
    for record in records[:5]:
        print(f"- sample_id: {record.get('sample_id')}")
        print(f"  source: {record.get('source_image')}")
        print(f"  target: {record.get('target_image')}")
        print(f"  instruction: {record.get('instruction')}")
        print(f"  img_id: {record.get('img_id')}")
        print(f"  turn_id: {record.get('turn_id')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
