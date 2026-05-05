from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models.instructpix2pix import InstructPix2PixEditor
from src.training.lora_utils import load_lora_weights_into_pipeline


class InstructPix2PixLoRAEditor(InstructPix2PixEditor):
    def __init__(self, *args, lora_path: str | Path | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.lora_path = Path(lora_path) if lora_path else None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "InstructPix2PixLoRAEditor":
        model_cfg = config.get("model", {})
        return cls(
            model_id=model_cfg.get("model_id", model_cfg.get("pretrained_model_name_or_path", "timbrooks/instruct-pix2pix")),
            cache_dir=model_cfg.get("cache_dir"),
            device=model_cfg.get("device", "auto"),
            dtype=model_cfg.get("dtype", "auto"),
            enable_xformers=bool(model_cfg.get("enable_xformers", True)),
            enable_attention_slicing=bool(model_cfg.get("enable_attention_slicing", True)),
            lora_path=model_cfg.get("lora_path"),
        )

    def load(self):
        super().load()
        if self.lora_path:
            load_lora_weights_into_pipeline(self.pipe, self.lora_path)
            print(f"Loaded LoRA weights: {self.lora_path}")
        return self
