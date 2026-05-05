from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GuidanceSetting:
    guidance_scale: float
    image_guidance_scale: float
    num_inference_steps: int = 30

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


DEFAULT_GUIDANCE: dict[str, list[tuple[float, float]]] = {
    "ColorAlteration": [(6.5, 1.8), (7.5, 1.7), (8.0, 1.6)],
    "ObjectRemoval": [(7.5, 1.5), (8.5, 1.4), (9.0, 1.3)],
    "Replacement": [(8.0, 1.4), (9.0, 1.3), (10.0, 1.2)],
    "BGReplacement": [(8.0, 1.2), (9.0, 1.1), (10.0, 1.0)],
    "StyleAlteration": [(8.0, 1.1), (9.5, 1.0), (11.0, 0.9)],
    "LowLevelEnhancement": [(5.5, 1.9), (6.5, 1.8), (7.5, 1.7)],
    "Generic": [(7.5, 1.5), (8.5, 1.3), (9.5, 1.2)],
}


def _setting_from_value(value: Any, default_steps: int) -> GuidanceSetting:
    if isinstance(value, GuidanceSetting):
        return value
    if isinstance(value, dict):
        return GuidanceSetting(
            guidance_scale=float(value.get("guidance_scale", 7.5)),
            image_guidance_scale=float(value.get("image_guidance_scale", 1.5)),
            num_inference_steps=int(value.get("num_inference_steps", default_steps)),
        )
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        steps = int(value[2]) if len(value) >= 3 else default_steps
        return GuidanceSetting(float(value[0]), float(value[1]), steps)
    raise ValueError(f"Invalid guidance setting: {value!r}")


def default_guidance_table(default_steps: int = 30) -> dict[str, list[GuidanceSetting]]:
    return {
        edit_type: [GuidanceSetting(gs, igs, default_steps) for gs, igs in values]
        for edit_type, values in DEFAULT_GUIDANCE.items()
    }


def guidance_table_from_config(config: dict[str, Any] | None = None) -> dict[str, list[GuidanceSetting]]:
    config = config or {}
    method_cfg = config.get("method", config)
    default_steps = int(
        method_cfg.get(
            "num_inference_steps",
            config.get("generation", {}).get("num_inference_steps", 30),
        )
    )
    table = default_guidance_table(default_steps)
    user_table = method_cfg.get("guidance_table") or method_cfg.get("adaptive_guidance") or {}
    if isinstance(user_table, dict):
        for edit_type, values in user_table.items():
            if not isinstance(values, list):
                raise ValueError(f"Guidance table for {edit_type} must be a list")
            table[str(edit_type)] = [_setting_from_value(value, default_steps) for value in values]
    return table


def get_guidance_settings(
    edit_type: str,
    config: dict[str, Any] | None = None,
    num_candidates: int | None = None,
) -> list[GuidanceSetting]:
    table = guidance_table_from_config(config)
    settings = list(table.get(edit_type) or table["Generic"])
    if not settings:
        settings = list(table["Generic"])
    if num_candidates is None:
        return settings
    if num_candidates <= len(settings):
        return settings[:num_candidates]
    repeated: list[GuidanceSetting] = []
    for idx in range(num_candidates):
        repeated.append(settings[idx % len(settings)])
    return repeated


def fixed_guidance_from_config(config: dict[str, Any] | None = None) -> GuidanceSetting:
    config = config or {}
    generation_cfg = config.get("generation", {})
    return GuidanceSetting(
        guidance_scale=float(generation_cfg.get("guidance_scale", 7.5)),
        image_guidance_scale=float(generation_cfg.get("image_guidance_scale", 1.5)),
        num_inference_steps=int(generation_cfg.get("num_inference_steps", 30)),
    )
