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
    parser = argparse.ArgumentParser(description="Optionally check/download FLUX.1 Kontext [dev].")
    parser.add_argument("--model-id", default="black-forest-labs/FLUX.1-Kontext-dev")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--confirm-large-download", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    setup_script_logging(PROJECT_ROOT / "logs" / "download_flux_kontext.log")
    cache_dir = Path(args.cache_dir) if args.cache_dir else PROJECT_ROOT / "weights" / "hf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Model id: {args.model_id}")
    print(f"Cache dir: {cache_dir}")
    print("FLUX.1 Kontext [dev] is optional for Step 1 and is a large gated model.")

    try:
        import torch
        from diffusers import FluxKontextPipeline
    except ImportError as exc:
        print(f"FLUX unavailable: {exc}")
        print("Install/upgrade diffusers to a version with FluxKontextPipeline before retrying.")
        return 0

    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            print(f"GPU {idx}: {props.name} ({props.total_memory / (1024**3):.2f} GiB)")

    if not args.confirm_large_download and not args.local_files_only:
        print("Skipping download because --confirm-large-download was not passed.")
        print("Run this script with --confirm-large-download only after confirming license access and disk space.")
        return 0

    try:
        pipe = FluxKontextPipeline.from_pretrained(
            args.model_id,
            cache_dir=str(cache_dir),
            torch_dtype=torch.bfloat16,
            local_files_only=args.local_files_only,
        )
        print("FLUX Kontext pipeline loaded successfully.")
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return 0
    except Exception as exc:
        print(f"FLUX unavailable: {type(exc).__name__}: {exc}")
        print("Common causes: gated Hugging Face license not accepted, missing HF token, insufficient disk, or old diffusers.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
