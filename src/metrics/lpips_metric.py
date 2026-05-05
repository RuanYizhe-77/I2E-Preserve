from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class LPIPSScorer:
    def __init__(self, enabled: bool = False, net: str = "alex", device: str = "auto") -> None:
        self.enabled = enabled
        self.net = net
        self.device_request = device
        self.model = None
        self.device = "cpu"
        self.available = False
        self.error: str | None = None

    def load(self) -> "LPIPSScorer":
        if not self.enabled:
            self.error = "disabled"
            return self
        try:
            import lpips
            import torch

            self.device = "cuda" if self.device_request == "auto" and torch.cuda.is_available() else self.device_request
            if self.device == "auto":
                self.device = "cpu"
            self.model = lpips.LPIPS(net=self.net).to(self.device)
            self.model.eval()
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False
        return self

    def distance(self, source_path: str | Path, edited_path: str | Path) -> float | None:
        if not self.available or self.model is None:
            return None
        import torch

        source = Image.open(source_path).convert("RGB")
        edited = Image.open(edited_path).convert("RGB").resize(source.size, Image.Resampling.BICUBIC)

        def to_tensor(image: Image.Image):
            array = np.asarray(image).astype("float32") / 127.5 - 1.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device)

        with torch.inference_mode():
            value = self.model(to_tensor(source), to_tensor(edited))
        return float(value.item())


def inverse_lpips(distance: float | None) -> float | None:
    if distance is None:
        return None
    return float(max(0.0, min(1.0, 1.0 - distance)))
