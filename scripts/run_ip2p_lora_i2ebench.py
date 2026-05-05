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
from src.models.instructpix2pix_lora import InstructPix2PixLoRAEditor
from src.utils.image import load_rgb_image, save_image
from src.utils.io import load_yaml, read_jsonl, relative_to_project, resolve_path, write_jsonl
from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fixed-guidance InstructPix2Pix + LoRA on I2EBench.")
    parser.add_argument("--config", default="configs/lora_eval_i2ebench.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--out", default="outputs/lora_eval/ip2p_lora_fixed")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "run_ip2p_lora_i2ebench.log")
    config = load_yaml(resolve_path(args.config))
    if args.lora_path:
        config.setdefault("model", {})["lora_path"] = args.lora_path
    records = read_jsonl(resolve_path(args.input))
    if args.limit:
        records = records[: args.limit]

    out_dir = resolve_path(args.out)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    gen = config.get("generation", {})

    editor = InstructPix2PixLoRAEditor.from_config(config).load()
    predictions = []
    try:
        for sample_index, record in enumerate(tqdm(records, desc="ip2p_lora_fixed"), start=1):
            try:
                source_path = resolve_record_image(record)
                instruction = str(record.get("instruction") or "")
                image = load_rgb_image(source_path, max_size=int(gen.get("max_image_size", 512)))
                uid = record_uid(sample_index, record)
                output_path = image_dir / f"{uid}.png"
                edited = editor.generate(
                    image=image,
                    instruction=instruction,
                    guidance_scale=float(gen.get("guidance_scale", 7.5)),
                    image_guidance_scale=float(gen.get("image_guidance_scale", 1.5)),
                    num_inference_steps=int(gen.get("num_inference_steps", 50)),
                    seed=int(gen.get("seed", 42)),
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
                        "seed": int(gen.get("seed", 42)),
                        "guidance_scale": float(gen.get("guidance_scale", 7.5)),
                        "image_guidance_scale": float(gen.get("image_guidance_scale", 1.5)),
                        "num_inference_steps": int(gen.get("num_inference_steps", 50)),
                        "lora_path": str(config.get("model", {}).get("lora_path")),
                        "output_path": relative_to_project(output_path),
                    }
                )
            except Exception as exc:
                print(f"WARNING: skipping sample_index={sample_index}: {exc}")
    finally:
        editor.unload()

    write_jsonl(out_dir / "predictions.jsonl", predictions)
    print(f"Processed samples: {len(predictions)}")
    print(f"Output: {out_dir}")
    return 0 if predictions else 2


if __name__ == "__main__":
    raise SystemExit(main())
