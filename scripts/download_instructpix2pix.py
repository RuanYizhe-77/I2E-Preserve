#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging import setup_script_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Download/cache the InstructPix2Pix baseline pipeline.")
    parser.add_argument("--model-id", default="timbrooks/instruct-pix2pix")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "download_instructpix2pix.log")
    print(f"Model id: {args.model_id}")
    cache_dir = Path(args.cache_dir) if args.cache_dir else PROJECT_ROOT / "weights" / "hf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache dir: {cache_dir}")

    try:
        import torch
        from diffusers import StableDiffusionInstructPix2PixPipeline
    except ImportError as exc:
        print(f"FAILED: missing dependency: {exc}")
        print("Install dependencies with: pip install diffusers transformers accelerate safetensors")
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Using dtype for load: {dtype}")

    try:
        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            args.model_id,
            cache_dir=str(cache_dir),
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=args.local_files_only,
        )
        print("Pipeline loaded successfully.")
        print(f"Pipeline class: {pipe.__class__.__name__}")
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return 0
    except Exception as exc:
        print(f"FAILED: could not load/cache InstructPix2Pix: {type(exc).__name__}: {exc}")
        print("If this is a network error, retry with Hugging Face access enabled.")
        print("If this is an auth/cache error, run `huggingface-cli login` or set HF_TOKEN.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
