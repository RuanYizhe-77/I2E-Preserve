from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.magicbrush import load_magicbrush_jsonl
from src.utils.io import resolve_path


class PairedEditingDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        resolution: int = 512,
        center_crop: bool = True,
        random_flip: bool = False,
        max_samples: int | None = None,
    ) -> None:
        records = load_magicbrush_jsonl(resolve_path(jsonl_path))
        if max_samples:
            records = records[:max_samples]
        self.records = records
        self.resolution = int(resolution)
        self.center_crop = center_crop
        self.random_flip = random_flip

    def __len__(self) -> int:
        return len(self.records)

    def _transform(self, image: Image.Image, do_flip: bool) -> torch.Tensor:
        image = image.convert("RGB")
        if self.center_crop:
            size = min(image.size)
            left = (image.width - size) // 2
            top = (image.height - size) // 2
            image = image.crop((left, top, left + size, top + size))
        image = image.resize((self.resolution, self.resolution), Image.Resampling.BICUBIC)
        if do_flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        array = np.asarray(image).astype("float32") / 127.5 - 1.0
        return torch.from_numpy(array).permute(2, 0, 1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        do_flip = self.random_flip and random.random() < 0.5
        source = Image.open(resolve_path(record["source_image"])).convert("RGB")
        target = Image.open(resolve_path(record["target_image"])).convert("RGB")
        return {
            "source_image": self._transform(source, do_flip),
            "target_image": self._transform(target, do_flip),
            "instruction": str(record["instruction"]),
            "sample_id": str(record.get("sample_id") or index),
        }
