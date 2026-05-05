from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from src.metrics.change_balance import compute_change_balance
from src.metrics.clip_score import ClipScorer
from src.metrics.lpips_metric import LPIPSScorer
from src.metrics.preservation import compute_preservation_details


def _normalize(values: list[float | None]) -> list[float]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return [0.5 for _ in values]
    min_value = min(present)
    max_value = max(present)
    if abs(max_value - min_value) < 1e-8:
        return [0.5 for _ in values]
    return [0.5 if value is None else (float(value) - min_value) / (max_value - min_value) for value in values]


class CandidateReranker:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.config = config
        scoring_cfg = config.get("scoring", {})
        metrics_cfg = config.get("metrics", {})
        clip_cfg = metrics_cfg.get("clip", {})
        lpips_cfg = metrics_cfg.get("lpips", {})
        self.alpha = float(scoring_cfg.get("alpha", 0.45))
        self.beta = float(scoring_cfg.get("beta", 0.35))
        self.gamma = float(scoring_cfg.get("gamma", 0.20))
        self.sigma = float(scoring_cfg.get("change_sigma", 0.15))
        self.target_change = scoring_cfg.get("target_change", {})
        self.preservation_weights = scoring_cfg.get("preservation_weights", {})
        self.random_seed = int(scoring_cfg.get("random_seed", 0))
        self.clip = ClipScorer(
            enabled=bool(clip_cfg.get("enabled", True)),
            model_name=str(clip_cfg.get("model_name", "ViT-B-32")),
            pretrained=str(clip_cfg.get("pretrained", "laion2b_s34b_b79k")),
            cache_dir=clip_cfg.get("cache_dir"),
            device=str(clip_cfg.get("device", "auto")),
        ).load()
        self.lpips = LPIPSScorer(
            enabled=bool(lpips_cfg.get("enabled", False)),
            net=str(lpips_cfg.get("net", "alex")),
            device=str(lpips_cfg.get("device", "auto")),
        ).load()

    def score_candidates(
        self,
        source_path: str | Path,
        instruction: str,
        edit_type: str,
        candidates: list[dict[str, Any]],
        selection_mode: str = "full",
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not candidates:
            raise ValueError("No candidates supplied for reranking")

        scored: list[dict[str, Any]] = []
        for candidate in candidates:
            output_path = candidate["output_path"]
            align = self.clip.image_text_similarity(output_path, instruction) if self.clip.available else None
            clip_image = self.clip.image_image_similarity(source_path, output_path) if self.clip.available else None
            preservation = compute_preservation_details(
                source_path,
                output_path,
                clip_image_similarity=clip_image,
                lpips_scorer=self.lpips if self.lpips.available else None,
                weights=self.preservation_weights,
            )
            change = 1.0 - float(preservation["source_preservation"])
            balance = compute_change_balance(change, edit_type, sigma=self.sigma, overrides=self.target_change)
            item = dict(candidate)
            item.update(
                {
                    "instruction_alignment": align,
                    "source_preservation": preservation["source_preservation"],
                    "clip_image_similarity": preservation["clip_image_similarity"],
                    "ssim": preservation["ssim"],
                    "lpips_distance": preservation["lpips_distance"],
                    "change_magnitude": change,
                    "change_balance": balance,
                    "clip_available": self.clip.available,
                    "clip_error": self.clip.error,
                    "lpips_available": self.lpips.available,
                    "lpips_error": self.lpips.error,
                }
            )
            scored.append(item)

        norm_align = _normalize([item["instruction_alignment"] for item in scored])
        norm_preserve = _normalize([item["source_preservation"] for item in scored])
        for item, align_n, preserve_n in zip(scored, norm_align, norm_preserve):
            full_score = self.alpha * align_n + self.beta * preserve_n + self.gamma * float(item["change_balance"])
            item["norm_instruction_alignment"] = align_n
            item["norm_source_preservation"] = preserve_n
            item["rerank_score"] = float(full_score)

        selected = self._select(scored, selection_mode)
        return selected, scored

    def _select(self, scored: list[dict[str, Any]], selection_mode: str) -> dict[str, Any]:
        mode = selection_mode.lower()
        if mode in {"full", "i2e_preserve_full", "fixed_rerank"}:
            return max(scored, key=lambda item: (float(item["rerank_score"]), -int(item.get("candidate_index", 0))))
        if mode in {"clip_only", "instruction_alignment"}:
            return max(scored, key=lambda item: (float(item["norm_instruction_alignment"]), -int(item.get("candidate_index", 0))))
        if mode in {"preserve_only", "source_preservation"}:
            return max(scored, key=lambda item: (float(item["norm_source_preservation"]), -int(item.get("candidate_index", 0))))
        if mode in {"random", "random_k"}:
            rng = random.Random(self.random_seed + int(scored[0].get("sample_index", 0)))
            return rng.choice(scored)
        if mode in {"first", "adaptive_guidance_only"}:
            return min(scored, key=lambda item: int(item.get("candidate_index", 0)))
        raise ValueError(f"Unknown selection mode: {selection_mode}")
