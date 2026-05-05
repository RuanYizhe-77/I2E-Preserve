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
from src.models.instructpix2pix import InstructPix2PixEditor
from src.utils.io import load_yaml, read_jsonl, relative_to_project, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run adaptive guidance plus preservation-aware reranking.")
    parser.add_argument("--config", default="configs/i2e_preserve.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs/i2e_preserve")
    parser.add_argument("--num_candidates", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_i2e_preserve.log")
    config = load_yaml(resolve_path(args.config))
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]

    num_candidates = int(args.num_candidates or config.get("method", {}).get("num_candidates", 6))
    out_dir = resolve_path(args.out)
    candidate_dir = out_dir / "candidates"
    image_dir = out_dir / "images"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    editor = InstructPix2PixEditor.from_config(config).load()
    reranker = CandidateReranker(config)
    print(f"Loaded InstructPix2Pix. {editor.cuda_memory_summary()}")
    print(f"CLIP available: {reranker.clip.available}; error: {reranker.clip.error}")
    print(f"LPIPS available: {reranker.lpips.available}; error: {reranker.lpips.error}")

    selected_records: list[dict] = []
    all_scored_candidates: list[dict] = []
    try:
        for sample_index, record in enumerate(tqdm(records, desc="i2e_preserve"), start=1):
            try:
                candidates = generate_candidates_for_record(
                    editor=editor,
                    record=record,
                    sample_index=sample_index,
                    out_dir=candidate_dir,
                    config=config,
                    num_candidates=num_candidates,
                    adaptive=True,
                    prefix="adaptive",
                )
                source_path = resolve_record_image(record)
                selected, scored = reranker.score_candidates(
                    source_path=source_path,
                    instruction=str(record.get("instruction") or ""),
                    edit_type=str(candidates[0]["edit_type"]),
                    candidates=candidates,
                    selection_mode="full",
                )
            except Exception as exc:
                print(f"WARNING: skipping sample_index={sample_index}: {exc}")
                continue

            final_path = image_dir / f"{selected['record_uid']}.png"
            shutil.copy2(resolve_path(selected["output_path"]), final_path)
            selected_out = dict(selected)
            selected_out["candidate_output_path"] = selected_out["output_path"]
            selected_out["output_path"] = relative_to_project(final_path)
            selected_records.append(selected_out)
            all_scored_candidates.extend(scored)

    finally:
        editor.unload()

    write_jsonl(out_dir / "selected.jsonl", selected_records)
    write_jsonl(out_dir / "candidates.jsonl", all_scored_candidates)
    print(f"Processed samples: {len(selected_records)}")
    print(f"Selected images: {image_dir}")
    print(f"Selected metadata: {out_dir / 'selected.jsonl'}")
    print(f"Candidate metadata: {out_dir / 'candidates.jsonl'}")
    return 0 if selected_records else 2


if __name__ == "__main__":
    raise SystemExit(main())
