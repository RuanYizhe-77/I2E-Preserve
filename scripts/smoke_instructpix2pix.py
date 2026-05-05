#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.instructpix2pix import InstructPix2PixEditor
from src.utils.image import load_rgb_image, make_side_by_side_grid, save_image
from src.utils.io import load_yaml, read_jsonl, resolve_path, slugify
from src.utils.logging import setup_script_logging


def resolve_record_image(record: dict) -> Path:
    path = Path(record["image_path"])
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a tiny InstructPix2Pix smoke test.")
    parser.add_argument("--config", default="configs/instructpix2pix_baseline.yaml")
    parser.add_argument("--input", required=True, help="Subset JSONL file.")
    parser.add_argument("--num_examples", type=int, default=1)
    parser.add_argument("--out", default="outputs/smoke/instructpix2pix")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "smoke_instructpix2pix.log")
    config_path = resolve_path(args.config)
    input_path = resolve_path(args.input)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_yaml(config_path)
    records = read_jsonl(input_path)
    usable = []
    for record in records:
        image_path = resolve_record_image(record)
        instruction = str(record.get("instruction") or "").strip()
        if image_path.exists() and instruction:
            usable.append((record, image_path, instruction))
        else:
            print(f"Skipping unusable record: image_exists={image_path.exists()} instruction_present={bool(instruction)}")
    if not usable:
        print("No usable records found for smoke test.")
        return 2

    num_examples = max(1, min(args.num_examples, 3, len(usable)))
    generation_cfg = config.get("generation", {})
    max_image_size = int(generation_cfg.get("max_image_size", 512))

    editor = InstructPix2PixEditor.from_config(config).load()
    print(f"Initial GPU memory: {editor.cuda_memory_summary()}")

    output_paths: list[Path] = []
    try:
        for idx, (record, image_path, instruction) in enumerate(usable[:num_examples], start=1):
            sample_id = str(record.get("sample_id") or f"sample_{idx:03d}")
            output_filename = str(record.get("output_filename") or f"{slugify(sample_id)}.png")
            output_path = out_dir / output_filename
            grid_path = out_dir / f"{Path(output_filename).stem}_grid.png"

            print(f"Running example {idx}/{num_examples}")
            print(f"  sample_id: {sample_id}")
            print(f"  image: {image_path}")
            print(f"  instruction: {instruction}")

            image = load_rgb_image(image_path, max_size=max_image_size)
            edited = editor.generate(
                image=image,
                instruction=instruction,
                guidance_scale=float(generation_cfg.get("guidance_scale", 7.5)),
                image_guidance_scale=float(generation_cfg.get("image_guidance_scale", 1.5)),
                num_inference_steps=int(generation_cfg.get("num_inference_steps", 30)),
                seed=int(generation_cfg.get("seed", 42)),
            )
            save_image(edited, output_path)
            grid = make_side_by_side_grid([image, edited], ["original", "instructpix2pix"])
            save_image(grid, grid_path)
            output_paths.extend([output_path, grid_path])
            print(f"  saved: {output_path}")
            print(f"  saved: {grid_path}")
            print(f"  GPU memory: {editor.cuda_memory_summary()}")
    finally:
        editor.unload()

    print("")
    print("Smoke test completed.")
    for path in output_paths:
        print(f"OUTPUT: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
