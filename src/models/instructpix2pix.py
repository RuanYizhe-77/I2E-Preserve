from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from PIL import Image


class InstructPix2PixEditor:
    def __init__(
        self,
        model_id: str = "timbrooks/instruct-pix2pix",
        cache_dir: str | Path | None = None,
        device: str = "auto",
        dtype: str = "auto",
        enable_xformers: bool = True,
        enable_attention_slicing: bool = True,
    ) -> None:
        self.model_id = model_id
        if cache_dir and not Path(cache_dir).is_absolute():
            cache_dir = Path(__file__).resolve().parents[2] / cache_dir
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.device_request = device
        self.dtype_request = dtype
        self.enable_xformers = enable_xformers
        self.enable_attention_slicing = enable_attention_slicing
        self.pipe = None
        self.device = "cpu"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "InstructPix2PixEditor":
        model_cfg = config.get("model", {})
        return cls(
            model_id=model_cfg.get("model_id", "timbrooks/instruct-pix2pix"),
            cache_dir=model_cfg.get("cache_dir"),
            device=model_cfg.get("device", "auto"),
            dtype=model_cfg.get("dtype", "auto"),
            enable_xformers=bool(model_cfg.get("enable_xformers", True)),
            enable_attention_slicing=bool(model_cfg.get("enable_attention_slicing", True)),
        )

    def load(self):
        try:
            import torch
            from diffusers import StableDiffusionInstructPix2PixPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Missing InstructPix2Pix dependencies. Install `diffusers transformers accelerate safetensors`."
            ) from exc

        if self.device_request == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.device_request

        if self.dtype_request == "auto":
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        else:
            dtype_map = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            torch_dtype = dtype_map.get(str(self.dtype_request).lower(), torch.float32)

        self.pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir,
            torch_dtype=torch_dtype,
            safety_checker=None,
        )
        if self.enable_attention_slicing and hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        if self.enable_xformers:
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                print("Enabled xformers memory efficient attention.")
            except Exception as exc:
                print(f"xformers attention not enabled: {exc}")
        self.pipe.to(self.device)
        return self

    def generate(
        self,
        image: Image.Image,
        instruction: str,
        guidance_scale: float = 7.5,
        image_guidance_scale: float = 1.5,
        num_inference_steps: int = 30,
        seed: int = 42,
    ) -> Image.Image:
        if self.pipe is None:
            raise RuntimeError("Pipeline is not loaded. Call load() first.")
        import torch

        generator_device = self.device if self.device == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        with torch.inference_mode():
            result = self.pipe(
                prompt=instruction,
                image=image,
                guidance_scale=guidance_scale,
                image_guidance_scale=image_guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator,
            )
        return result.images[0]

    def cuda_memory_summary(self) -> str:
        try:
            import torch
        except ImportError:
            return "torch unavailable"
        if not torch.cuda.is_available():
            return "CUDA unavailable"
        idx = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(idx) / (1024**3)
        reserved = torch.cuda.memory_reserved(idx) / (1024**3)
        max_allocated = torch.cuda.max_memory_allocated(idx) / (1024**3)
        return (
            f"cuda:{idx} allocated={allocated:.2f} GiB "
            f"reserved={reserved:.2f} GiB max_allocated={max_allocated:.2f} GiB"
        )

    def unload(self) -> None:
        self.pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
