#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.methods.edit_type_classifier import classify_edit_type
from src.utils.io import read_jsonl, resolve_path
from src.utils.logging import setup_script_logging


def find_metadata(method_dir: Path) -> Path:
    for name in ["selected.jsonl", "predictions.jsonl"]:
        path = method_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No selected.jsonl or predictions.jsonl found in {method_dir}")


def normalize_text(value: object) -> str:
    return str(value or "").strip()


def round_suffix_from_json(path: Path, dimension: str) -> str:
    stem = path.stem
    if stem == dimension:
        return ""
    prefix = f"{dimension}_"
    if stem.startswith(prefix):
        return stem[len(dimension) :]
    return ""


def build_round_lookup(i2e_root: Path) -> dict[tuple[str, str, str], str]:
    """Map (dimension, image filename, instruction) to I2EBench round suffix.

    I2EBench multi-round editing stores later rounds in files such as
    BGReplacement_2nd.json and expects outputs in EditResult_2nd. Matching this
    metadata prevents repeated source filenames from overwriting each other.
    """
    lookup: dict[tuple[str, str, str], str] = {}
    edit_data = i2e_root / "EditData"
    if not edit_data.is_dir():
        return lookup
    for dim_dir in sorted(path for path in edit_data.iterdir() if path.is_dir()):
        dimension = dim_dir.name
        for meta_path in sorted(dim_dir.glob("*.json")):
            suffix = round_suffix_from_json(meta_path, dimension)
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"WARNING: could not read round metadata {meta_path}: {exc}")
                continue
            if isinstance(data, dict):
                items = data.values()
            elif isinstance(data, list):
                items = data
            else:
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                image_name = normalize_text(item.get("image") or item.get("filename") or item.get("file"))
                if not image_name:
                    continue
                for key in ("ori_exp", "div_exp", "instruction", "edit_instruction", "prompt"):
                    instruction = normalize_text(item.get(key))
                    if instruction:
                        lookup.setdefault((dimension, image_name, instruction), suffix)
    return lookup


def result_root_name(base_name: str, suffix: str) -> str:
    if not suffix:
        return base_name
    return f"{base_name}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Export generated images into I2EBench EditResult layout.")
    parser.add_argument("--method-dir", required=True)
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--i2ebench-root", default="data/i2ebench/EditBench")
    parser.add_argument("--ori", action="store_true", help="Export to EditResult_ori instead of EditResult.")
    parser.add_argument(
        "--round-aware",
        action="store_true",
        help="Route multi-round samples to EditResult_2nd/EditResult_3nd/etc. by matching official EditData JSON.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "export_i2ebench_format.log")
    method_dir = resolve_path(args.method_dir)
    method_name = args.method_name or method_dir.name
    i2e_root = resolve_path(args.i2ebench_root)
    base_result_root = "EditResult_ori" if args.ori else "EditResult"
    round_lookup = build_round_lookup(i2e_root) if args.round_aware else {}
    rows = read_jsonl(find_metadata(method_dir))

    copied = 0
    overwritten = 0
    round_matched = 0
    round_unmatched = 0
    skipped = 0
    seen_destinations: set[Path] = set()
    for row in rows:
        src = resolve_path(row["output_path"])
        if not src.exists():
            print(f"WARNING: missing generated image: {src}")
            skipped += 1
            continue
        dimension = row.get("dimension") or row.get("edit_type") or classify_edit_type(row.get("instruction"))
        if dimension == "LowLevelEnhancement":
            dimension = row.get("dimension") or "LowLevelEnhancement"
        original_name = row.get("original_filename") or Path(str(row.get("image_path", src.name))).name
        round_suffix = ""
        if args.round_aware:
            lookup_key = (str(dimension), str(original_name), normalize_text(row.get("instruction")))
            round_suffix = round_lookup.get(lookup_key, "")
            if lookup_key in round_lookup:
                round_matched += 1
            else:
                round_unmatched += 1
        dst_root = i2e_root / result_root_name(base_result_root, round_suffix)
        dst = dst_root / str(dimension) / method_name / str(original_name)
        if dst.exists() or dst in seen_destinations:
            overwritten += 1
        seen_destinations.add(dst)
        print(f"{src} -> {dst}")
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        copied += 1

    print(f"Copied: {copied}")
    print(f"Overwritten filename collisions: {overwritten}")
    if args.round_aware:
        print(f"Round-aware matches: {round_matched}")
        print(f"Round-aware unmatched fallback-to-first-round: {round_unmatched}")
    print(f"Skipped: {skipped}")
    print("")
    print("Official I2EBench note:")
    print("- The official evaluator expects EditResult*/<dimension>/<method_name>/<original_filename>.")
    print("- Edit PROJECT_ROOT and EDIT_MODELS inside the official eval scripts before running them.")
    print("- Use --round-aware for multi-round subsets to avoid filename collisions across EditResult_2nd/3nd/etc.")
    return 0 if copied else 2


if __name__ == "__main__":
    raise SystemExit(main())
