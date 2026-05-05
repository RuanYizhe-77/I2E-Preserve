#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.change_balance import compute_change_balance
from src.metrics.clip_score import ClipScorer
from src.metrics.lpips_metric import LPIPSScorer
from src.metrics.preservation import compute_preservation_details
from src.methods.candidate_generation import record_uid, resolve_record_image
from src.methods.edit_type_classifier import classify_edit_type
from src.utils.io import load_yaml, read_jsonl, resolve_path
from src.utils.logging import setup_script_logging


FIELDNAMES = [
    "method",
    "sample_index",
    "record_uid",
    "sample_id",
    "dimension",
    "category",
    "edit_type",
    "instruction_alignment",
    "clip_image_similarity",
    "ssim",
    "lpips_distance",
    "source_preservation",
    "change_magnitude",
    "change_balance",
    "composite_score",
    "image_path",
    "output_path",
]


def metadata_file(method_dir: Path) -> Path | None:
    for name in ["selected.jsonl", "predictions.jsonl"]:
        path = method_dir / name
        if path.exists():
            return path
    return None


def load_predictions(method_dir: Path) -> dict[int, dict[str, Any]]:
    path = metadata_file(method_dir)
    if path is None:
        print(f"WARNING: no selected.jsonl or predictions.jsonl in {method_dir}")
        return {}
    rows = read_jsonl(path)
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        sample_index = row.get("sample_index")
        if sample_index is None:
            continue
        out[int(sample_index)] = row
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def aggregate(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    numeric = [
        "instruction_alignment",
        "clip_image_similarity",
        "ssim",
        "lpips_distance",
        "source_preservation",
        "change_magnitude",
        "change_balance",
        "composite_score",
    ]
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    out = []
    for group_key, group_rows in sorted(groups.items()):
        item = {key: value for key, value in zip(keys, group_key)}
        item["num_samples"] = len(group_rows)
        for metric in numeric:
            values = [float(row[metric]) for row in group_rows if row.get(metric) not in {None, ""}]
            item[metric] = mean(values) if values else ""
        out.append(item)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute local proxy metrics for generated outputs.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--out", default="outputs/metrics/metrics.csv")
    parser.add_argument("--config", default="configs/i2e_preserve.yaml")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "evaluate_local_metrics.log")
    config = load_yaml(resolve_path(args.config))
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]

    metrics_cfg = config.get("metrics", {})
    clip_cfg = metrics_cfg.get("clip", {})
    lpips_cfg = metrics_cfg.get("lpips", {})
    scoring_cfg = config.get("scoring", {})
    clip = ClipScorer(
        enabled=bool(clip_cfg.get("enabled", True)),
        model_name=str(clip_cfg.get("model_name", "ViT-B-32")),
        pretrained=str(clip_cfg.get("pretrained", "laion2b_s34b_b79k")),
        cache_dir=clip_cfg.get("cache_dir"),
        device=str(clip_cfg.get("device", "auto")),
    ).load()
    lpips = LPIPSScorer(
        enabled=bool(lpips_cfg.get("enabled", False)),
        net=str(lpips_cfg.get("net", "alex")),
        device=str(lpips_cfg.get("device", "auto")),
    ).load()
    print(f"CLIP available: {clip.available}; error: {clip.error}")
    print(f"LPIPS available: {lpips.available}; error: {lpips.error}")

    rows: list[dict[str, Any]] = []
    for method_arg in args.methods:
        method_dir = resolve_path(method_arg)
        method_name = method_dir.name
        predictions = load_predictions(method_dir)
        for sample_index, record in enumerate(records, start=1):
            pred = predictions.get(sample_index)
            if not pred:
                continue
            source_path = resolve_record_image(record)
            output_path = resolve_path(pred["output_path"])
            instruction = str(record.get("instruction") or pred.get("instruction") or "")
            edit_type = classify_edit_type(record=record, instruction=instruction)
            align = clip.image_text_similarity(output_path, instruction) if clip.available else None
            clip_image = clip.image_image_similarity(source_path, output_path) if clip.available else None
            preservation = compute_preservation_details(
                source_path,
                output_path,
                clip_image_similarity=clip_image,
                lpips_scorer=lpips if lpips.available else None,
                weights=scoring_cfg.get("preservation_weights", {}),
            )
            change = 1.0 - float(preservation["source_preservation"])
            balance = compute_change_balance(
                change,
                edit_type,
                sigma=float(scoring_cfg.get("change_sigma", 0.15)),
                overrides=scoring_cfg.get("target_change", {}),
            )
            align01 = ((align + 1.0) / 2.0) if align is not None else 0.5
            composite = (
                float(scoring_cfg.get("alpha", 0.45)) * align01
                + float(scoring_cfg.get("beta", 0.35)) * float(preservation["source_preservation"])
                + float(scoring_cfg.get("gamma", 0.20)) * balance
            )
            rows.append(
                {
                    "method": method_name,
                    "sample_index": sample_index,
                    "record_uid": pred.get("record_uid") or record_uid(sample_index, record),
                    "sample_id": record.get("sample_id"),
                    "dimension": record.get("dimension"),
                    "category": record.get("category"),
                    "edit_type": edit_type,
                    "instruction_alignment": align,
                    "clip_image_similarity": preservation["clip_image_similarity"],
                    "ssim": preservation["ssim"],
                    "lpips_distance": preservation["lpips_distance"],
                    "source_preservation": preservation["source_preservation"],
                    "change_magnitude": change,
                    "change_balance": balance,
                    "composite_score": composite,
                    "image_path": str(source_path),
                    "output_path": str(output_path),
                }
            )

    out_path = resolve_path(args.out)
    write_csv(out_path, rows, FIELDNAMES)
    summary_path = out_path.with_name(out_path.stem + "_summary.csv")
    category_path = out_path.with_name(out_path.stem + "_category_summary.csv")
    summary = aggregate(rows, ["method"])
    category = aggregate(rows, ["method", "edit_type", "dimension", "category"])
    summary_fields = ["method", "num_samples"] + FIELDNAMES[7:15]
    category_fields = ["method", "edit_type", "dimension", "category", "num_samples"] + FIELDNAMES[7:15]
    write_csv(summary_path, summary, summary_fields)
    write_csv(category_path, category, category_fields)

    print(f"Rows: {len(rows)}")
    print(f"Metrics: {out_path}")
    print(f"Summary: {summary_path}")
    print(f"Category summary: {category_path}")
    for row in summary:
        print(
            f"{row['method']}: n={row['num_samples']} "
            f"composite={row.get('composite_score')} ssim={row.get('ssim')}"
        )
    return 0 if rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
