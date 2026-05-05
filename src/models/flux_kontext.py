from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from PIL import Image


class FluxKontextEditor:
    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-Kontext-dev",
        cache_dir: str | Path | None = None,
        device: str = "auto",
        dtype: str = "bfloat16",
        enable_cpu_offload: bool = True,
    ) -> None:
        self.model_id = model_id
        if cache_dir and not Path(cache_dir).is_absolute():
            cache_dir = Path(__file__).resolve().parents[2] / cache_dir
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.device_request = device
        self.dtype_request = dtype
        self.enable_cpu_offload = enable_cpu_offload
        self.pipe = None
        self.device = "cpu"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FluxKontextEditor":
        model_cfg = config.get("model", {})
        return cls(
            model_id=model_cfg.get("model_id", "black-forest-labs/FLUX.1-Kontext-dev"),
            cache_dir=model_cfg.get("cache_dir"),
            device=model_cfg.get("device", "auto"),
            dtype=model_cfg.get("dtype", "bfloat16"),
            enable_cpu_offload=bool(model_cfg.get("enable_cpu_offload", True)),
        )

    def load(self):
        try:
            import torch
            from diffusers import FluxKontextPipeline
        except ImportError as exc:
            raise RuntimeError(
                "FLUX Kontext requires a Diffusers version that provides `FluxKontextPipeline`. "
                "Install or upgrade diffusers, then retry."
            ) from exc

        if self.device_request == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.device_request

        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(str(self.dtype_request).lower(), torch.bfloat16)

        self.pipe = FluxKontextPipeline.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir,
            torch_dtype=torch_dtype,
        )
        if self.device == "cuda" and self.enable_cpu_offload and hasattr(self.pipe, "enable_model_cpu_offload"):
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)
        return self

    def generate(
        self,
        image: Image.Image,
        instruction: str,
        guidance_scale: float = 2.5,
        num_inference_steps: int = 28,
        seed: int = 42,
    ) -> Image.Image:
        if self.pipe is None:
            raise RuntimeError("Pipeline is not loaded. Call load() first.")
        import torch

        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.inference_mode():
            result = self.pipe(
                image=image,
                prompt=instruction,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator,
            )
        return result.images[0]

    def unload(self) -> None:
        self.pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
