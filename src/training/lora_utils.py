from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def list_attention_modules(unet: torch.nn.Module) -> list[str]:
    names = []
    for name, module in unet.named_modules():
        if any(token in name for token in ["to_q", "to_k", "to_v", "to_out.0"]):
            names.append(name)
    return names


def inject_lora_into_unet(
    unet: torch.nn.Module,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: list[str] | None = None,
) -> torch.nn.Module:
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise RuntimeError("LoRA injection requires `peft`. Install with `pip install peft`.") from exc

    target_modules = target_modules or ["to_q", "to_k", "to_v", "to_out.0"]
    lora_config = LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        init_lora_weights="gaussian",
        target_modules=target_modules,
        lora_dropout=float(dropout),
    )
    if not hasattr(unet, "add_adapter"):
        raise RuntimeError("This Diffusers UNet does not expose add_adapter; upgrade diffusers/peft.")
    unet.add_adapter(lora_config)
    return unet


def trainable_parameter_summary(module: torch.nn.Module) -> dict[str, int | float]:
    total = 0
    trainable = 0
    for param in module.parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
    pct = 100.0 * trainable / total if total else 0.0
    return {"trainable": trainable, "total": total, "trainable_percent": pct}


def print_trainable_parameters(module: torch.nn.Module) -> dict[str, int | float]:
    summary = trainable_parameter_summary(module)
    print(
        "LoRA trainable parameters: "
        f"{summary['trainable']:,} / {summary['total']:,} "
        f"({summary['trainable_percent']:.4f}%)"
    )
    return summary


def lora_state_dict(unet: torch.nn.Module) -> dict[str, torch.Tensor]:
    try:
        from peft import get_peft_model_state_dict

        return get_peft_model_state_dict(unet)
    except Exception:
        return {key: value for key, value in unet.state_dict().items() if "lora" in key.lower()}


def save_lora_weights(unet: torch.nn.Module, save_dir: str | Path) -> Path:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    state = lora_state_dict(unet)
    try:
        from diffusers import StableDiffusionInstructPix2PixPipeline

        StableDiffusionInstructPix2PixPipeline.save_lora_weights(
            save_directory=save_dir,
            unet_lora_layers=state,
            safe_serialization=True,
        )
        path = save_dir / "pytorch_lora_weights.safetensors"
        if path.exists():
            return path
    except Exception as exc:
        print(f"WARNING: diffusers LoRA save path failed, falling back to torch.save: {exc}")
    path = save_dir / "pytorch_lora_weights.bin"
    torch.save(state, path)
    return path


def load_lora_weights_into_pipeline(pipe: Any, lora_path: str | Path) -> None:
    lora_path = Path(lora_path)
    if lora_path.is_file():
        lora_dir = lora_path.parent
        weight_name = lora_path.name
    else:
        lora_dir = lora_path
        weight_name = "pytorch_lora_weights.safetensors" if (lora_dir / "pytorch_lora_weights.safetensors").exists() else "pytorch_lora_weights.bin"
    if hasattr(pipe, "load_lora_weights"):
        pipe.load_lora_weights(str(lora_dir), weight_name=weight_name)
        return
    raise RuntimeError("Pipeline does not expose load_lora_weights; cannot load LoRA checkpoint.")
