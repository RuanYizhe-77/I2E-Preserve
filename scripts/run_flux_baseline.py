#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.methods.candidate_generation import record_uid, resolve_record_image
from src.methods.candidate_reranking import CandidateReranker
from src.methods.edit_type_classifier import classify_edit_type
from src.models.flux_kontext import FluxKontextEditor
from src.utils.image import load_rgb_image, save_image
from src.utils.io import load_yaml, read_jsonl, relative_to_project, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Optional FLUX.1 Kontext baseline.")
    parser.add_argument("--config", default="configs/flux_comparison.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs/flux_baseline")
    parser.add_argument("--num_candidates", type=int, default=None)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_flux_baseline.log")
    config = load_yaml(resolve_path(args.config))
    if not bool(config.get("enabled", False)):
        print("FLUX comparison skipped because config has enabled=false.")
        return 0

    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]

    generation_cfg = config.get("generation", {})
    method_cfg = config.get("method", {})
    num_candidates = int(args.num_candidates or method_cfg.get("num_candidates", 1))
    seeds = [int(seed) for seed in method_cfg.get("seeds", [generation_cfg.get("seed", 42)])]
    while len(seeds) < num_candidates:
        seeds.append(seeds[-1] + 1)
    out_dir = resolve_path(args.out)
    image_dir = out_dir / "images"
    candidate_dir = out_dir / "candidates"
    image_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    try:
        editor = FluxKontextEditor.from_config(config).load()
    except Exception as exc:
        print(f"FLUX unavailable; skipping without failing main pipeline: {exc}")
        return 0

    selected_records: list[dict] = []
    all_candidates: list[dict] = []
    reranker = CandidateReranker(config) if num_candidates > 1 else None
    try:
        for sample_index, record in enumerate(tqdm(records, desc="flux_baseline"), start=1):
            try:
                source_path = resolve_record_image(record)
                instruction = str(record.get("instruction") or "").strip()
                edit_type = classify_edit_type(record=record, instruction=instruction)
                image = load_rgb_image(source_path, max_size=int(generation_cfg.get("max_image_size", 768)))
                uid = record_uid(sample_index, record)
                candidates = []
                for candidate_index in range(1, num_candidates + 1):
                    output_path = candidate_dir / f"{uid}_flux{candidate_index:02d}.png"
                    edited = editor.generate(
                        image=image,
                        instruction=instruction,
                        guidance_scale=float(generation_cfg.get("guidance_scale", 2.5)),
                        num_inference_steps=int(generation_cfg.get("num_inference_steps", 28)),
                        seed=seeds[candidate_index - 1],
                    )
                    save_image(edited, output_path)
                    candidates.append(
                        {
                            "sample_index": sample_index,
                            "record_uid": uid,
                            "sample_id": record.get("sample_id"),
                            "image_path": relative_to_project(source_path),
                            "original_filename": source_path.name,
                            "instruction": instruction,
                            "dimension": record.get("dimension"),
                            "category": record.get("category"),
                            "edit_type": edit_type,
                            "candidate_index": candidate_index,
                            "seed": seeds[candidate_index - 1],
                            "guidance_scale": float(generation_cfg.get("guidance_scale", 2.5)),
                            "num_inference_steps": int(generation_cfg.get("num_inference_steps", 28)),
                            "output_path": relative_to_project(output_path),
                        }
                    )
                if reranker:
                    selected, scored = reranker.score_candidates(source_path, instruction, edit_type, candidates, "full")
                    all_candidates.extend(scored)
                else:
                    selected = candidates[0]
                    all_candidates.extend(candidates)
                final_path = image_dir / f"{selected['record_uid']}.png"
                shutil.copy2(resolve_path(selected["output_path"]), final_path)
                selected = dict(selected)
                selected["candidate_output_path"] = selected["output_path"]
                selected["output_path"] = relative_to_project(final_path)
                selected_records.append(selected)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print(f"FLUX OOM at sample_index={sample_index}; stopping: {exc}")
                    break
                print(f"WARNING: FLUX skipping sample_index={sample_index}: {exc}")
            except Exception as exc:
                print(f"WARNING: FLUX skipping sample_index={sample_index}: {exc}")
    finally:
        editor.unload()

    write_jsonl(out_dir / "selected.jsonl", selected_records)
    write_jsonl(out_dir / "candidates.jsonl", all_candidates)
    print(f"FLUX selected samples: {len(selected_records)}")
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
