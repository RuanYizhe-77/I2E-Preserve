from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _load_pair(source_path: str | Path, edited_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    source = Image.open(source_path).convert("RGB")
    edited = Image.open(edited_path).convert("RGB").resize(source.size, Image.Resampling.BICUBIC)
    return np.asarray(source), np.asarray(edited)


def compute_ssim(source_path: str | Path, edited_path: str | Path) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise RuntimeError("scikit-image is required for SSIM. Install `scikit-image`.") from exc

    source, edited = _load_pair(source_path, edited_path)
    score = structural_similarity(source, edited, channel_axis=2, data_range=255)
    return float(max(0.0, min(1.0, score)))
