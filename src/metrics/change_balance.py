from __future__ import annotations

import math

TARGET_CHANGE = {
    "ColorAlteration": 0.20,
    "ObjectRemoval": 0.25,
    "Replacement": 0.35,
    "BGReplacement": 0.45,
    "StyleAlteration": 0.50,
    "LowLevelEnhancement": 0.15,
    "Generic": 0.30,
}


def target_change_for_edit_type(edit_type: str | None, overrides: dict[str, float] | None = None) -> float:
    table = dict(TARGET_CHANGE)
    if overrides:
        table.update({str(key): float(value) for key, value in overrides.items()})
    return float(table.get(edit_type or "Generic", table["Generic"]))


def compute_change_balance(change: float, edit_type: str | None, sigma: float = 0.15, overrides: dict[str, float] | None = None) -> float:
    target = target_change_for_edit_type(edit_type, overrides)
    sigma = max(float(sigma), 1e-6)
    value = math.exp(-(((float(change) - target) ** 2) / (2.0 * sigma * sigma)))
    return float(max(0.0, min(1.0, value)))
