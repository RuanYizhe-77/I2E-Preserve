#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.methods.candidate_generation import generate_candidates_for_record
from src.models.instructpix2pix import InstructPix2PixEditor
from src.utils.io import load_yaml, read_jsonl, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate fixed-guidance InstructPix2Pix candidates.")
    parser.add_argument("--config", default="configs/i2e_preserve.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs/ip2p_candidates")
    parser.add_argument("--num_candidates", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_ip2p_candidates.log")
    config = load_yaml(resolve_path(args.config))
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]

    out_dir = resolve_path(args.out)
    candidate_dir = out_dir / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    editor = InstructPix2PixEditor.from_config(config).load()
    all_candidates: list[dict] = []
    try:
        for sample_index, record in enumerate(tqdm(records, desc="ip2p_candidates"), start=1):
            try:
                candidates = generate_candidates_for_record(
                    editor=editor,
                    record=record,
                    sample_index=sample_index,
                    out_dir=candidate_dir,
                    config=config,
                    num_candidates=args.num_candidates,
                    adaptive=False,
                    prefix="fixed",
                )
            except Exception as exc:
                print(f"WARNING: skipping sample_index={sample_index}: {exc}")
                continue
            all_candidates.extend(candidates)
    finally:
        editor.unload()

    write_jsonl(out_dir / "candidates.jsonl", all_candidates)
    print(f"Candidate images: {candidate_dir}")
    print(f"Candidate records: {len(all_candidates)}")
    return 0 if all_candidates else 2


if __name__ == "__main__":
    raise SystemExit(main())
