#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.paired_editing_dataset import PairedEditingDataset
from src.training.checkpointing import checkpoint_dir, resolve_resume_checkpoint, update_latest, write_train_state
from src.training.lora_utils import inject_lora_into_unet, list_attention_modules, print_trainable_parameters, save_lora_weights
from src.training.train_utils import copy_config, make_lr_scheduler, set_seed
from src.utils.io import load_yaml, resolve_path
from src.utils.logging import setup_script_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight LoRA adapters for InstructPix2Pix.")
    parser.add_argument("--config", default="configs/lora_train_magicbrush.yaml")
    parser.add_argument("--train_jsonl", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def collate_fn(examples: list[dict], tokenizer) -> dict:
    source = torch.stack([example["source_image"] for example in examples])
    target = torch.stack([example["target_image"] for example in examples])
    instructions = [example["instruction"] for example in examples]
    sample_ids = [example["sample_id"] for example in examples]
    tokenized = tokenizer(
        instructions,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return {
        "source_image": source,
        "target_image": target,
        "input_ids": tokenized.input_ids,
        "attention_mask": tokenized.attention_mask,
        "instruction": instructions,
        "sample_id": sample_ids,
    }


def append_loss(loss_csv: Path, row: dict) -> None:
    loss_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = loss_csv.exists()
    with loss_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "loss", "lr"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    args = parse_args()
    setup_script_logging(PROJECT_ROOT / "logs" / "train_lora_instructpix2pix.log")

    try:
        from accelerate import Accelerator
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise RuntimeError("Training requires accelerate, diffusers, transformers, and peft.") from exc

    config = load_yaml(resolve_path(args.config))
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})
    if args.train_jsonl:
        data_cfg["train_jsonl"] = args.train_jsonl
    if args.output_dir:
        training_cfg["output_dir"] = args.output_dir
    if args.max_train_steps:
        training_cfg["max_train_steps"] = args.max_train_steps
    if args.debug:
        data_cfg["max_train_samples"] = min(int(data_cfg.get("max_train_samples", 20)), 20)
        training_cfg["max_train_steps"] = min(int(training_cfg.get("max_train_steps", 10)), 10)

    output_dir = resolve_path(training_cfg.get("output_dir", "outputs/lora_checkpoints/ip2p_lora_r8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    copy_config(config, output_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=int(training_cfg.get("gradient_accumulation_steps", 1)),
        mixed_precision=str(training_cfg.get("mixed_precision", "fp16")),
        log_with=None if config.get("logging", {}).get("log_with") in {None, "none", False} else config.get("logging", {}).get("log_with"),
        project_dir=str(output_dir / "accelerate_logs"),
    )
    set_seed(int(training_cfg.get("seed", 42)) + accelerator.process_index)
    if bool(training_cfg.get("allow_tf32", False)) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    model_id = str(model_cfg.get("pretrained_model_name_or_path", "timbrooks/instruct-pix2pix"))
    cache_dir = model_cfg.get("cache_dir")
    cache_dir = str(resolve_path(cache_dir)) if cache_dir else None
    revision = model_cfg.get("revision")

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", cache_dir=cache_dir, revision=revision)
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", cache_dir=cache_dir, revision=revision)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", cache_dir=cache_dir, revision=revision)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", cache_dir=cache_dir, revision=revision)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", cache_dir=cache_dir, revision=revision)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    if bool(training_cfg.get("gradient_checkpointing", True)) and hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()

    print("UNet attention module candidates:")
    for name in list_attention_modules(unet)[:80]:
        print(f"  {name}")
    inject_lora_into_unet(
        unet,
        rank=int(model_cfg.get("lora_rank", 8)),
        alpha=int(model_cfg.get("lora_alpha", 16)),
        dropout=float(model_cfg.get("lora_dropout", 0.0)),
        target_modules=list(model_cfg.get("target_modules", ["to_q", "to_k", "to_v", "to_out.0"])),
    )
    param_summary = print_trainable_parameters(unet)
    write_train_state(output_dir / "parameter_summary.json", param_summary)

    dataset = PairedEditingDataset(
        jsonl_path=data_cfg.get("train_jsonl"),
        resolution=int(data_cfg.get("resolution", 512)),
        center_crop=bool(data_cfg.get("center_crop", True)),
        random_flip=bool(data_cfg.get("random_flip", False)),
        max_samples=data_cfg.get("max_train_samples"),
    )
    if len(dataset) == 0:
        raise RuntimeError("Training dataset is empty.")
    train_loader = DataLoader(
        dataset,
        batch_size=int(training_cfg.get("train_batch_size", 1)),
        shuffle=True,
        num_workers=int(training_cfg.get("dataloader_num_workers", 0)),
        collate_fn=lambda examples: collate_fn(examples, tokenizer),
    )

    trainable_params = [param for param in unet.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(training_cfg.get("learning_rate", 1e-4)))
    max_train_steps = int(training_cfg.get("max_train_steps", 5000))
    # Accelerate steps prepared schedulers once per process. Scale the scheduler
    # horizon so a requested global-step run keeps the intended LR schedule.
    scheduler_total_steps = max_train_steps * max(1, int(getattr(accelerator, "num_processes", 1)))
    lr_scheduler = make_lr_scheduler(
        training_cfg.get("lr_scheduler", "cosine"),
        optimizer,
        int(training_cfg.get("lr_warmup_steps", 0)),
        scheduler_total_steps,
    )
    if accelerator.is_main_process:
        print(f"Scheduler total steps: {scheduler_total_steps} for {max_train_steps} global training steps")

    unet, optimizer, train_loader, lr_scheduler = accelerator.prepare(unet, optimizer, train_loader, lr_scheduler)
    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device)
    vae.eval()
    text_encoder.eval()

    resume_ckpt = resolve_resume_checkpoint(output_dir, args.resume_from_checkpoint)
    global_step = 0
    if resume_ckpt:
        print(f"Resuming accelerator state from {resume_ckpt}")
        accelerator.load_state(str(resume_ckpt / "accelerator_state"))
        state_path = resume_ckpt / "train_state.json"
        if state_path.exists():
            with state_path.open("r", encoding="utf-8") as handle:
                global_step = int(json.load(handle).get("global_step", 0))

    progress = tqdm(total=max_train_steps, initial=global_step, disable=not accelerator.is_local_main_process)
    loss_csv = output_dir / "training_loss.csv"
    checkpointing_steps = int(training_cfg.get("checkpointing_steps", 500))
    scale = float(getattr(vae.config, "scaling_factor", 0.18215))

    while global_step < max_train_steps:
        for batch in train_loader:
            with accelerator.accumulate(unet):
                source = batch["source_image"].to(accelerator.device, dtype=torch.float32)
                target = batch["target_image"].to(accelerator.device, dtype=torch.float32)
                input_ids = batch["input_ids"].to(accelerator.device)
                with torch.no_grad():
                    source_latents = vae.encode(source).latent_dist.mode() * scale
                    target_latents = vae.encode(target).latent_dist.sample() * scale
                    encoder_hidden_states = text_encoder(input_ids)[0]
                noise = torch.randn_like(target_latents)
                bsz = target_latents.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=target_latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(target_latents, noise, timesteps)
                latent_model_input = torch.cat([noisy_latents, source_latents], dim=1)
                model_pred = unet(latent_model_input, timesteps, encoder_hidden_states).sample
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, float(training_cfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                progress.update(1)
                loss_value = accelerator.gather(loss.detach()).mean().item()
                lr_value = lr_scheduler.get_last_lr()[0]
                if accelerator.is_main_process:
                    append_loss(loss_csv, {"step": global_step, "loss": loss_value, "lr": lr_value})
                progress.set_postfix(loss=f"{loss_value:.4f}", lr=f"{lr_value:.2e}")

                if checkpointing_steps > 0 and global_step % checkpointing_steps == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        unwrapped_unet = accelerator.unwrap_model(unet)
                        ckpt = checkpoint_dir(output_dir, global_step)
                        ckpt.mkdir(parents=True, exist_ok=True)
                        lora_path = save_lora_weights(unwrapped_unet, ckpt)
                        accelerator.save_state(str(ckpt / "accelerator_state"))
                        write_train_state(
                            ckpt / "train_state.json",
                            {"global_step": global_step, "lora_path": str(lora_path), "parameter_summary": param_summary},
                        )
                        update_latest(output_dir, ckpt)
                        print(f"Saved checkpoint: {ckpt}")
                if global_step >= max_train_steps:
                    break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        lora_path = save_lora_weights(accelerator.unwrap_model(unet), final_dir)
        write_train_state(
            final_dir / "train_state.json",
            {"global_step": global_step, "lora_path": str(lora_path), "parameter_summary": param_summary},
        )
        update_latest(output_dir, final_dir)
        print(f"Training complete at step {global_step}")
        print(f"Final LoRA checkpoint: {final_dir}")
    accelerator.end_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
