#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.magicbrush import read_magicbrush_metadata, row_to_magicbrush_record
from src.utils.io import relative_to_project, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


def prepare_from_local(root: Path, max_samples: int) -> list[dict]:
    records = []
    for idx, row in enumerate(read_magicbrush_metadata(root), start=1):
        record = row_to_magicbrush_record(row, root, idx)
        if record:
            records.append(record)
            if len(records) >= max_samples:
                break
        else:
            print(f"WARNING: skipping broken local row {idx}")
    return records


def _save_hf_image(image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    image.convert("RGB").save(path, quality=95)


def _preferred_image_paths(image_dir: Path, sample_id: str) -> tuple[Path, Path]:
    source_png = image_dir / f"{sample_id}_source.png"
    target_png = image_dir / f"{sample_id}_target.png"
    if source_png.exists() and target_png.exists():
        return source_png, target_png
    return image_dir / f"{sample_id}_source.jpg", image_dir / f"{sample_id}_target.jpg"


def prepare_from_hf(
    root: Path,
    split: str,
    max_samples: int,
    progress_every: int = 100,
    streaming: bool = False,
) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Missing dependency `datasets`. Install with `pip install datasets`.") from exc

    image_dir = root / "images" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = root / "hf_cache"
    dataset = load_dataset("osunlp/MagicBrush", split=split, streaming=streaming, cache_dir=str(cache_dir))
    records = []
    for idx, row in enumerate(dataset, start=1):
        if len(records) >= max_samples:
            break
        try:
            img_id = str(row.get("img_id") or f"img{idx:06d}")
            turn_id = str(row.get("turn_index") or idx)
            sample_id = f"{img_id}_{turn_id}"
            source_path, target_path = _preferred_image_paths(image_dir, sample_id)
            _save_hf_image(row["source_img"], source_path)
            _save_hf_image(row["target_img"], target_path)
            instruction = str(row.get("instruction") or "").strip()
            if not instruction:
                print(f"WARNING: skipping HF row {idx} without instruction")
                continue
            records.append(
                {
                    "sample_id": sample_id,
                    "source_image": relative_to_project(source_path),
                    "target_image": relative_to_project(target_path),
                    "instruction": instruction,
                    "img_id": img_id,
                    "turn_id": turn_id,
                }
            )
            if progress_every and len(records) % progress_every == 0:
                print(f"Prepared {len(records)}/{max_samples} MagicBrush pairs")
        except Exception as exc:
            print(f"WARNING: skipping HF row {idx}: {exc}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare MagicBrush JSONL subsets.")
    parser.add_argument("--root", default="data/magicbrush")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--out", default=None)
    parser.add_argument("--source", choices=["auto", "local", "hf"], default="auto")
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream from Hugging Face instead of downloading/caching the split first.",
    )
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "prepare_magicbrush_subset.log")
    root = resolve_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    out = resolve_path(args.out) if args.out else root / "subsets" / f"magicbrush_{args.split}_{args.max_samples}.jsonl"

    records = []
    if args.source in {"auto", "local"}:
        records = prepare_from_local(root, args.max_samples)
    if not records and args.source in {"auto", "hf"}:
        mode = "streaming" if args.streaming else "local HF cache"
        print(f"No local records found; trying Hugging Face dataset osunlp/MagicBrush via {mode}.")
        records = prepare_from_hf(root, args.split, args.max_samples, streaming=args.streaming)

    verified = []
    for record in records:
        source = resolve_path(record["source_image"])
        target = resolve_path(record["target_image"])
        if source.exists() and target.exists() and record.get("instruction"):
            verified.append(record)
        else:
            print(f"WARNING: skipping missing/broken record: {record}")

    count = write_jsonl(out, verified)
    print(f"Wrote {count} records to {out}")
    return 0 if count else 2


if __name__ == "__main__":
    raise SystemExit(main())
