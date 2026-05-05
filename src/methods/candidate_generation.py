from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from src.methods.adaptive_guidance import GuidanceSetting, fixed_guidance_from_config, get_guidance_settings
from src.methods.edit_type_classifier import classify_edit_type
from src.utils.image import load_rgb_image, save_image
from src.utils.io import relative_to_project, resolve_path, slugify


def record_uid(sample_index: int, record: dict[str, Any]) -> str:
    sample_id = str(record.get("sample_id") or f"sample_{sample_index:05d}")
    return f"{sample_index:05d}_{slugify(sample_id)}"


def resolve_record_image(record: dict[str, Any]) -> Path:
    path = Path(str(record["image_path"]))
    if path.is_absolute():
        return path
    return resolve_path(path)


def seeds_for_candidates(config: dict[str, Any], num_candidates: int) -> list[int]:
    method_cfg = config.get("method", {})
    generation_cfg = config.get("generation", {})
    configured = method_cfg.get("seeds") or generation_cfg.get("seeds")
    if configured:
        seeds = [int(seed) for seed in configured]
    else:
        start = int(method_cfg.get("seed", generation_cfg.get("seed", 42)))
        seeds = [start + idx for idx in range(num_candidates)]
    while len(seeds) < num_candidates:
        seeds.append(seeds[-1] + 1)
    return seeds[:num_candidates]


def settings_for_candidates(
    edit_type: str,
    config: dict[str, Any],
    num_candidates: int,
    adaptive: bool = True,
) -> list[GuidanceSetting]:
    if adaptive:
        return get_guidance_settings(edit_type, config=config, num_candidates=num_candidates)
    setting = fixed_guidance_from_config(config)
    return [setting for _ in range(num_candidates)]


def generate_candidates_for_record(
    editor: Any,
    record: dict[str, Any],
    sample_index: int,
    out_dir: str | Path,
    config: dict[str, Any],
    num_candidates: int,
    adaptive: bool = True,
    prefix: str = "candidate",
    max_image_size: int | None = None,
) -> list[dict[str, Any]]:
    source_path = resolve_record_image(record)
    instruction = str(record.get("instruction") or "").strip()
    if not source_path.exists():
        raise FileNotFoundError(f"Missing source image: {source_path}")
    if not instruction:
        raise ValueError(f"Missing instruction for record index {sample_index}")

    generation_cfg = config.get("generation", {})
    max_size = max_image_size if max_image_size is not None else int(generation_cfg.get("max_image_size", 512))
    image = load_rgb_image(source_path, max_size=max_size)
    edit_type = classify_edit_type(record=record, instruction=instruction)
    uid = record_uid(sample_index, record)
    settings = settings_for_candidates(edit_type, config, num_candidates, adaptive=adaptive)
    seeds = seeds_for_candidates(config, num_candidates)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    for candidate_index, (setting, seed) in enumerate(zip(settings, seeds), start=1):
        output_name = f"{uid}_{prefix}{candidate_index:02d}.png"
        output_path = out_dir / output_name
        edited: Image.Image = editor.generate(
            image=image,
            instruction=instruction,
            guidance_scale=setting.guidance_scale,
            image_guidance_scale=setting.image_guidance_scale,
            num_inference_steps=setting.num_inference_steps,
            seed=seed,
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
                "seed": seed,
                "guidance_scale": setting.guidance_scale,
                "image_guidance_scale": setting.image_guidance_scale,
                "num_inference_steps": setting.num_inference_steps,
                "output_path": relative_to_project(output_path),
            }
        )
    return candidates
