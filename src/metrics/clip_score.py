from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image


class ClipScorer:
    def __init__(
        self,
        enabled: bool = True,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        cache_dir: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.enabled = enabled
        self.model_name = model_name
        self.pretrained = pretrained
        if cache_dir and not Path(cache_dir).is_absolute():
            cache_dir = Path(__file__).resolve().parents[2] / cache_dir
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.device_request = device
        self.device = "cpu"
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.available = False
        self.error: str | None = None

    def load(self) -> "ClipScorer":
        if not self.enabled:
            self.error = "disabled"
            return self
        try:
            import open_clip

            self.device = "cuda" if self.device_request == "auto" and torch.cuda.is_available() else self.device_request
            if self.device == "auto":
                self.device = "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                cache_dir=self.cache_dir,
            )
            self.model = model.to(self.device).eval()
            self.preprocess = preprocess
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False
        return self

    def _image_features(self, image: str | Path | Image.Image):
        if not self.available or self.model is None or self.preprocess is None:
            return None
        if isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        else:
            pil_image = Image.open(image).convert("RGB")
        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def _text_features(self, text: str):
        if not self.available or self.model is None or self.tokenizer is None:
            return None
        tokens = self.tokenizer([text]).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def image_text_similarity(self, image: str | Path | Image.Image, text: str) -> float | None:
        image_features = self._image_features(image)
        text_features = self._text_features(text)
        if image_features is None or text_features is None:
            return None
        return float((image_features @ text_features.T).item())

    def image_image_similarity(self, source: str | Path | Image.Image, edited: str | Path | Image.Image) -> float | None:
        source_features = self._image_features(source)
        edited_features = self._image_features(edited)
        if source_features is None or edited_features is None:
            return None
        return float((source_features @ edited_features.T).item())
