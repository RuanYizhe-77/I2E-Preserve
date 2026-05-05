#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.methods.candidate_generation import record_uid, resolve_record_image
from src.methods.edit_type_classifier import classify_edit_type
from src.models.instructpix2pix import InstructPix2PixEditor
from src.utils.image import load_rgb_image, save_image
from src.utils.io import read_jsonl, relative_to_project, resolve_path, write_jsonl, load_yaml
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fixed single-output InstructPix2Pix baseline.")
    parser.add_argument("--config", default="configs/instructpix2pix_baseline.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="outputs/ip2p_baseline")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_ip2p_baseline.log")
    config = load_yaml(resolve_path(args.config))
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]

    out_dir = resolve_path(args.out)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    generation_cfg = config.get("generation", {})
    guidance_scale = float(generation_cfg.get("guidance_scale", 7.5))
    image_guidance_scale = float(generation_cfg.get("image_guidance_scale", 1.5))
    steps = int(generation_cfg.get("num_inference_steps", 30))
    seed = int(generation_cfg.get("seed", 42))
    max_image_size = int(generation_cfg.get("max_image_size", 512))

    editor = InstructPix2PixEditor.from_config(config).load()
    print(f"Loaded InstructPix2Pix. {editor.cuda_memory_summary()}")
    predictions: list[dict] = []
    try:
        for sample_index, record in enumerate(tqdm(records, desc="ip2p_baseline"), start=1):
            source_path = resolve_record_image(record)
            instruction = str(record.get("instruction") or "").strip()
            if not source_path.exists() or not instruction:
                print(f"WARNING: skipping sample_index={sample_index} image_exists={source_path.exists()} instruction={bool(instruction)}")
                continue
            uid = record_uid(sample_index, record)
            output_path = image_dir / f"{uid}.png"
            image = load_rgb_image(source_path, max_size=max_image_size)
            edited = editor.generate(
                image=image,
                instruction=instruction,
                guidance_scale=guidance_scale,
                image_guidance_scale=image_guidance_scale,
                num_inference_steps=steps,
                seed=seed,
            )
            save_image(edited, output_path)
            predictions.append(
                {
                    "sample_index": sample_index,
                    "record_uid": uid,
                    "sample_id": record.get("sample_id"),
                    "image_path": relative_to_project(source_path),
                    "original_filename": source_path.name,
                    "instruction": instruction,
                    "dimension": record.get("dimension"),
                    "category": record.get("category"),
                    "edit_type": classify_edit_type(record=record, instruction=instruction),
                    "seed": seed,
                    "guidance_scale": guidance_scale,
                    "image_guidance_scale": image_guidance_scale,
                    "num_inference_steps": steps,
                    "output_path": relative_to_project(output_path),
                }
            )
    finally:
        editor.unload()

    write_jsonl(out_dir / "predictions.jsonl", predictions)
    print(f"Processed samples: {len(predictions)}")
    print(f"Images: {image_dir}")
    print(f"Metadata: {out_dir / 'predictions.jsonl'}")
    return 0 if predictions else 2


if __name__ == "__main__":
    raise SystemExit(main())
