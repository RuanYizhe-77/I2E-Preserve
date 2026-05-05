#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import resolve_path
from src.utils.logging import setup_script_logging


def maybe_plot_loss(loss_csv: Path, out_png: Path) -> Path | None:
    if not loss_csv.exists():
        return None
    try:
        import pandas as pd
        import matplotlib.pyplot as plt

        frame = pd.read_csv(loss_csv)
        if frame.empty:
            return None
        out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(7, 4))
        plt.plot(frame["step"], frame["loss"])
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
        return out_png
    except Exception as exc:
        print(f"WARNING: could not plot loss: {exc}")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a LoRA training report.")
    parser.add_argument("--checkpoint-dir", default="outputs/lora_checkpoints/debug")
    parser.add_argument("--metrics", default="outputs/lora_reports/step2_step3_comparison.csv")
    parser.add_argument("--out", default="outputs/lora_reports/training_report.md")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "make_lora_training_report.log")
    ckpt_dir = resolve_path(args.checkpoint_dir)
    out = resolve_path(args.out)
    config_path = ckpt_dir / "resolved_config.json"
    param_path = ckpt_dir / "parameter_summary.json"
    loss_csv = ckpt_dir / "training_loss.csv"
    latest_state = ckpt_dir / "latest" / "train_state.json"
    metrics_path = resolve_path(args.metrics)
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    params = json.loads(param_path.read_text()) if param_path.exists() else {}
    state = json.loads(latest_state.read_text()) if latest_state.exists() else {}
    loss_plot = maybe_plot_loss(loss_csv, out.with_name("training_loss.png"))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write("# LoRA Training Report\n\n")
        handle.write("This report describes lightweight LoRA adaptation of InstructPix2Pix. It is not full diffusion fine-tuning.\n\n")
        handle.write("## Configuration\n\n")
        model = config.get("model", {})
        data = config.get("data", {})
        training = config.get("training", {})
        handle.write(f"- Base model: `{model.get('pretrained_model_name_or_path')}`\n")
        handle.write(f"- LoRA rank: `{model.get('lora_rank')}`\n")
        handle.write(f"- LoRA alpha: `{model.get('lora_alpha')}`\n")
        handle.write(f"- Dataset JSONL: `{data.get('train_jsonl')}`\n")
        handle.write(f"- Dataset max samples: `{data.get('max_train_samples')}`\n")
        handle.write(f"- Precision: `{training.get('mixed_precision')}`\n")
        handle.write(f"- Batch size: `{training.get('train_batch_size')}`\n")
        handle.write(f"- Gradient accumulation: `{training.get('gradient_accumulation_steps')}`\n")
        handle.write(f"- Max steps: `{training.get('max_train_steps')}`\n")
        handle.write(f"- Checkpoint dir: `{ckpt_dir}`\n")
        handle.write(f"- Latest state: `{latest_state if latest_state.exists() else 'missing'}`\n")
        handle.write("\n## Parameters\n\n")
        handle.write(f"- Trainable parameters: `{params.get('trainable', 'unknown')}`\n")
        handle.write(f"- Total UNet parameters: `{params.get('total', 'unknown')}`\n")
        handle.write(f"- Trainable percent: `{params.get('trainable_percent', 'unknown')}`\n")
        handle.write("\n## Training State\n\n")
        handle.write(f"- Global step: `{state.get('global_step', 'unknown')}`\n")
        handle.write(f"- LoRA path: `{state.get('lora_path', 'unknown')}`\n")
        if loss_plot:
            handle.write(f"- Loss plot: `{loss_plot}`\n")
        handle.write("\n## Transfer Evaluation\n\n")
        if metrics_path.exists():
            handle.write(metrics_path.read_text()[:4000])
            handle.write("\n")
        else:
            handle.write("Transfer metrics are not available yet.\n")
        handle.write("\n## Limitations\n\n")
        handle.write("- MagicBrush adaptation may not improve every I2EBench dimension.\n")
        handle.write("- Local proxy metrics are imperfect.\n")
        handle.write("- Official I2EBench and human evaluation are needed for stronger claims.\n")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
