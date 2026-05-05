from __future__ import annotations

from pathlib import Path

from .lpips_metric import LPIPSScorer, inverse_lpips
from .ssim_metric import compute_ssim


def combine_preservation_scores(
    ssim_score: float | None = None,
    clip_image_similarity: float | None = None,
    lpips_distance: float | None = None,
    weights: dict[str, float] | None = None,
) -> float:
    weights = weights or {"ssim": 0.6, "clip_image": 0.3, "lpips": 0.1}
    values: list[tuple[float, float]] = []
    if ssim_score is not None:
        values.append((float(ssim_score), float(weights.get("ssim", 1.0))))
    if clip_image_similarity is not None:
        values.append((float((clip_image_similarity + 1.0) / 2.0), float(weights.get("clip_image", 1.0))))
    inv_lpips = inverse_lpips(lpips_distance)
    if inv_lpips is not None:
        values.append((inv_lpips, float(weights.get("lpips", 1.0))))
    if not values:
        return 0.5
    denom = sum(weight for _, weight in values)
    if denom <= 0:
        return 0.5
    score = sum(value * weight for value, weight in values) / denom
    return float(max(0.0, min(1.0, score)))


def compute_preservation_details(
    source_path: str | Path,
    edited_path: str | Path,
    clip_image_similarity: float | None = None,
    lpips_scorer: LPIPSScorer | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, float | None]:
    ssim_score = compute_ssim(source_path, edited_path)
    lpips_distance = lpips_scorer.distance(source_path, edited_path) if lpips_scorer else None
    preserve = combine_preservation_scores(
        ssim_score=ssim_score,
        clip_image_similarity=clip_image_similarity,
        lpips_distance=lpips_distance,
        weights=weights,
    )
    return {
        "ssim": ssim_score,
        "clip_image_similarity": clip_image_similarity,
        "lpips_distance": lpips_distance,
        "source_preservation": preserve,
    }
