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

from src.methods.candidate_generation import generate_candidates_for_record, resolve_record_image
from src.methods.candidate_reranking import CandidateReranker
from src.models.instructpix2pix_lora import InstructPix2PixLoRAEditor
from src.utils.io import load_yaml, read_jsonl, relative_to_project, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run InstructPix2Pix + LoRA with Step 2 reranking on I2EBench.")
    parser.add_argument("--config", default="configs/lora_eval_i2ebench.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--out", default="outputs/lora_eval/ip2p_lora_rerank")
    parser.add_argument("--num_candidates", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_ip2p_lora_rerank_i2ebench.log")
    config = load_yaml(resolve_path(args.config))
    if args.lora_path:
        config.setdefault("model", {})["lora_path"] = args.lora_path
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]
    num_candidates = int(args.num_candidates or config.get("method", {}).get("num_candidates", 4))

    out_dir = resolve_path(args.out)
    candidate_dir = out_dir / "candidates"
    image_dir = out_dir / "images"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    editor = InstructPix2PixLoRAEditor.from_config(config).load()
    reranker = CandidateReranker(config)
    selected_records = []
    all_candidates = []
    try:
        for sample_index, record in enumerate(tqdm(records, desc="ip2p_lora_rerank"), start=1):
            try:
                candidates = generate_candidates_for_record(
                    editor=editor,
                    record=record,
                    sample_index=sample_index,
                    out_dir=candidate_dir,
                    config=config,
                    num_candidates=num_candidates,
                    adaptive=True,
                    prefix="lora",
                )
                source_path = resolve_record_image(record)
                selected, scored = reranker.score_candidates(
                    source_path=source_path,
                    instruction=str(record.get("instruction") or ""),
                    edit_type=str(candidates[0]["edit_type"]),
                    candidates=candidates,
                    selection_mode="full",
                )
                final_path = image_dir / f"{selected['record_uid']}.png"
                shutil.copy2(resolve_path(selected["output_path"]), final_path)
                selected = dict(selected)
                selected["candidate_output_path"] = selected["output_path"]
                selected["output_path"] = relative_to_project(final_path)
                selected["lora_path"] = str(config.get("model", {}).get("lora_path"))
                selected_records.append(selected)
                all_candidates.extend(scored)
            except Exception as exc:
                print(f"WARNING: skipping sample_index={sample_index}: {exc}")
    finally:
        editor.unload()

    write_jsonl(out_dir / "selected.jsonl", selected_records)
    write_jsonl(out_dir / "candidates.jsonl", all_candidates)
    print(f"Processed samples: {len(selected_records)}")
    print(f"Output: {out_dir}")
    return 0 if selected_records else 2


if __name__ == "__main__":
    raise SystemExit(main())
