from __future__ import annotations

import re
from typing import Any

SUPPORTED_EDIT_TYPES = {
    "ColorAlteration",
    "ObjectRemoval",
    "Replacement",
    "BGReplacement",
    "StyleAlteration",
    "LowLevelEnhancement",
    "Generic",
}

LOW_LEVEL_DIMENSIONS = {
    "Deblurring",
    "HazeRemoval",
    "Lowlight",
    "NoiseRemoval",
    "RainRemoval",
    "RegionAccuracy",
    "ShadowRemoval",
    "SnowRemoval",
    "WatermarkRemoval",
}


def normalize_edit_type(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if text in SUPPORTED_EDIT_TYPES:
        return text
    if text in LOW_LEVEL_DIMENSIONS:
        return "LowLevelEnhancement"

    compact = re.sub(r"[^a-z0-9]+", "", text.lower())
    aliases = {
        "color": "ColorAlteration",
        "coloralteration": "ColorAlteration",
        "colouralteration": "ColorAlteration",
        "objectremoval": "ObjectRemoval",
        "removeobject": "ObjectRemoval",
        "replacement": "Replacement",
        "objectreplacement": "Replacement",
        "bgreplacement": "BGReplacement",
        "backgroundreplacement": "BGReplacement",
        "stylealteration": "StyleAlteration",
        "styletransfer": "StyleAlteration",
        "lowlevel": "LowLevelEnhancement",
        "lowlevelenhancement": "LowLevelEnhancement",
        "enhancement": "LowLevelEnhancement",
        "generic": "Generic",
    }
    return aliases.get(compact)


def classify_edit_type(
    instruction: str | None = None,
    dimension: str | None = None,
    category: str | None = None,
    record: dict[str, Any] | None = None,
) -> str:
    if record:
        dimension = dimension or record.get("dimension") or record.get("edit_type")
        category = category or record.get("category")
        instruction = instruction or record.get("instruction")

    for candidate in [dimension, category]:
        edit_type = normalize_edit_type(candidate)
        if edit_type:
            return edit_type

    text = (instruction or "").lower()
    patterns = [
        ("ColorAlteration", r"\b(color|colour|red|blue|green|yellow|black|white|purple|pink|orange)\b|change .*colou?r"),
        ("ObjectRemoval", r"\b(remove|erase|delete|eliminate|get rid of|take out)\b"),
        ("BGReplacement", r"\b(background|backdrop|sky|scene|scenery|surroundings|environment)\b"),
        ("StyleAlteration", r"\b(style|cartoon|watercolor|watercolour|oil painting|sketch|anime|van gogh|painting)\b"),
        ("LowLevelEnhancement", r"\b(brighten|low light|sharpen|deblur|enhance|denoise|remove noise|haze|rain|snow|shadow|watermark)\b"),
        ("Replacement", r"\b(replace|swap|change object|change the object|substitute)\b"),
    ]
    for edit_type, pattern in patterns:
        if re.search(pattern, text):
            return edit_type
    return "Generic"
