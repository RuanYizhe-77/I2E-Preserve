#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.methods.candidate_generation import generate_candidates_for_record, resolve_record_image
from src.methods.candidate_reranking import CandidateReranker
from src.models.instructpix2pix import InstructPix2PixEditor
from src.utils.io import load_yaml, read_jsonl, relative_to_project, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


METHOD_SPECS = {
    "ip2p_single": {"num_candidates": 1, "adaptive": False, "selection_mode": "first", "prefix": "single"},
    "ip2p_random_k": {"adaptive": False, "selection_mode": "random", "prefix": "random"},
    "ip2p_clip_only": {"adaptive": False, "selection_mode": "clip_only", "prefix": "clip"},
    "ip2p_preserve_only": {"adaptive": False, "selection_mode": "preserve_only", "prefix": "preserve"},
    "ip2p_fixed_rerank": {"adaptive": False, "selection_mode": "fixed_rerank", "prefix": "fixed"},
    "ip2p_adaptive_guidance_only": {"num_candidates": 1, "adaptive": True, "selection_mode": "first", "prefix": "adaptive_only"},
    "i2e_preserve_full": {"adaptive": True, "selection_mode": "full", "prefix": "full"},
}


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_ablation_config(path: Path) -> dict[str, Any]:
    config = load_yaml(path)
    base_config_path = config.get("base_config")
    if base_config_path:
        base = load_yaml(resolve_path(base_config_path))
        config = deep_update(base, {key: value for key, value in config.items() if key != "base_config"})
    return config


def parse_methods(value: str | None, config: dict[str, Any]) -> list[str]:
    if value:
        methods = [item.strip() for item in value.split(",") if item.strip()]
    else:
        methods = list(config.get("ablation", {}).get("methods", METHOD_SPECS.keys()))
    unknown = [method for method in methods if method not in METHOD_SPECS]
    if unknown:
        raise ValueError(f"Unknown ablation methods: {unknown}")
    return methods


def run_method(
    method_name: str,
    records: list[dict],
    out_root: Path,
    config: dict[str, Any],
    editor: InstructPix2PixEditor,
    reranker: CandidateReranker,
    default_num_candidates: int,
) -> int:
    spec = METHOD_SPECS[method_name]
    method_dir = out_root / method_name
    candidate_dir = method_dir / "candidates"
    image_dir = method_dir / "images"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    num_candidates = int(spec.get("num_candidates", default_num_candidates))
    selected_records: list[dict] = []
    all_scored_candidates: list[dict] = []

    for sample_index, record in enumerate(tqdm(records, desc=method_name), start=1):
        try:
            candidates = generate_candidates_for_record(
                editor=editor,
                record=record,
                sample_index=sample_index,
                out_dir=candidate_dir,
                config=config,
                num_candidates=num_candidates,
                adaptive=bool(spec["adaptive"]),
                prefix=str(spec["prefix"]),
            )
            source_path = resolve_record_image(record)
            selected, scored = reranker.score_candidates(
                source_path=source_path,
                instruction=str(record.get("instruction") or ""),
                edit_type=str(candidates[0]["edit_type"]),
                candidates=candidates,
                selection_mode=str(spec["selection_mode"]),
            )
        except Exception as exc:
            print(f"WARNING: {method_name} skipping sample_index={sample_index}: {exc}")
            continue
        final_path = image_dir / f"{selected['record_uid']}.png"
        shutil.copy2(resolve_path(selected["output_path"]), final_path)
        selected_out = dict(selected)
        selected_out["method"] = method_name
        selected_out["candidate_output_path"] = selected_out["output_path"]
        selected_out["output_path"] = relative_to_project(final_path)
        selected_records.append(selected_out)
        for item in scored:
            item = dict(item)
            item["method"] = method_name
            all_scored_candidates.append(item)

    write_jsonl(method_dir / "selected.jsonl", selected_records)
    write_jsonl(method_dir / "candidates.jsonl", all_scored_candidates)
    print(f"{method_name}: selected {len(selected_records)} samples")
    return len(selected_records)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run InstructPix2Pix ablations.")
    parser.add_argument("--config", default="configs/ablation.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs/ablations")
    parser.add_argument("--methods", default=None, help="Comma-separated subset of ablation methods.")
    parser.add_argument("--num_candidates", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_ablation.log")
    config = load_ablation_config(resolve_path(args.config))
    methods = parse_methods(args.methods, config)
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]
    default_num_candidates = int(args.num_candidates or config.get("ablation", {}).get("num_candidates", 4))
    out_root = resolve_path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    editor = InstructPix2PixEditor.from_config(config).load()
    reranker = CandidateReranker(config)
    completed = {}
    try:
        for method in methods:
            completed[method] = run_method(method, records, out_root, config, editor, reranker, default_num_candidates)
    finally:
        editor.unload()

    print("Ablation completed:")
    for method, count in completed.items():
        print(f"  {method}: {count}")
    return 0 if any(completed.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
