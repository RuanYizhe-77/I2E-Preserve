#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.flux_kontext import FluxKontextEditor
from src.utils.image import load_rgb_image, make_side_by_side_grid, save_image
from src.utils.io import load_yaml, read_jsonl, resolve_path, slugify
from src.utils.logging import setup_script_logging


def resolve_record_image(record: dict) -> Path:
    path = Path(record["image_path"])
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a one-example optional FLUX Kontext smoke test.")
    parser.add_argument("--config", default="configs/flux_kontext.yaml")
    parser.add_argument("--input", required=True, help="Subset JSONL file.")
    parser.add_argument("--out", default="outputs/smoke/flux_kontext")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "smoke_flux_kontext.log")
    config_path = resolve_path(args.config)
    input_path = resolve_path(args.input)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        config = load_yaml(config_path)
        records = read_jsonl(input_path)
    except Exception as exc:
        print(f"FLUX smoke test unavailable: {exc}")
        return 0

    selected = None
    for record in records:
        image_path = resolve_record_image(record)
        instruction = str(record.get("instruction") or "").strip()
        if image_path.exists() and instruction:
            selected = (record, image_path, instruction)
            break
    if selected is None:
        print("FLUX smoke test unavailable: no usable input record.")
        return 0

    generation_cfg = config.get("generation", {})
    max_image_size = int(generation_cfg.get("max_image_size", 1024))
    record, image_path, instruction = selected

    try:
        editor = FluxKontextEditor.from_config(config).load()
    except Exception as exc:
        print(f"FLUX smoke test unavailable: {type(exc).__name__}: {exc}")
        print("This is expected if license access, dependencies, disk, or GPU memory are not ready.")
        return 0

    output_paths: list[Path] = []
    try:
        sample_id = str(record.get("sample_id") or "flux_sample")
        output_filename = str(record.get("output_filename") or f"{slugify(sample_id)}.png")
        output_path = out_dir / output_filename
        grid_path = out_dir / f"{Path(output_filename).stem}_grid.png"

        print("Running one FLUX Kontext smoke example.")
        print(f"  sample_id: {sample_id}")
        print(f"  image: {image_path}")
        print(f"  instruction: {instruction}")

        image = load_rgb_image(image_path, max_size=max_image_size)
        edited = editor.generate(
            image=image,
            instruction=instruction,
            guidance_scale=float(generation_cfg.get("guidance_scale", 2.5)),
            num_inference_steps=int(generation_cfg.get("num_inference_steps", 28)),
            seed=int(generation_cfg.get("seed", 42)),
        )
        save_image(edited, output_path)
        grid = make_side_by_side_grid([image, edited], ["original", "flux_kontext"])
        save_image(grid, grid_path)
        output_paths.extend([output_path, grid_path])
    except Exception as exc:
        print(f"FLUX smoke test failed gracefully: {type(exc).__name__}: {exc}")
        return 0
    finally:
        editor.unload()

    print("FLUX smoke test completed.")
    for path in output_paths:
        print(f"OUTPUT: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
