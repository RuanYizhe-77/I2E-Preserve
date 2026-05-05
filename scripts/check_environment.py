#!/usr/bin/env python
from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

try:
    import importlib.metadata as importlib_metadata
except ImportError:  # Python 3.7 in older conda environments.
    try:
        import importlib_metadata  # type: ignore
    except ImportError:
        importlib_metadata = None  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging import setup_script_logging


def package_version(name: str) -> str:
    if importlib_metadata is not None:
        try:
            return importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:  # type: ignore[attr-defined]
            return "not installed"
    try:
        import pkg_resources

        return pkg_resources.get_distribution(name).version
    except Exception:
        return "not installed"


def main() -> int:
    setup_script_logging(PROJECT_ROOT / "logs" / "check_environment.log")

    print(f"Python: {sys.version.replace(chr(10), ' ')}")
    print(f"Platform: {platform.platform()}")
    print(f"Conda env: {os.environ.get('CONDA_DEFAULT_ENV', 'not active')}")
    print(f"Executable: {sys.executable}")

    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA device count: {torch.cuda.device_count()}")
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            total_gib = props.total_memory / (1024**3)
            print(f"GPU {idx}: {props.name} ({total_gib:.2f} GiB)")
    except Exception as exc:
        print(f"torch: unavailable ({exc})")

    print(f"diffusers: {package_version('diffusers')}")
    print(f"transformers: {package_version('transformers')}")
    print(f"accelerate: {package_version('accelerate')}")
    print(f"xformers: {package_version('xformers')}")
    print(f"huggingface_hub: {package_version('huggingface_hub')}")

    try:
        from huggingface_hub import constants

        print(f"Hugging Face cache: {constants.HF_HUB_CACHE}")
    except Exception:
        print(f"Hugging Face cache: {os.environ.get('HF_HOME') or os.path.expanduser('~/.cache/huggingface')}")

    usage = shutil.disk_usage(PROJECT_ROOT)
    print(
        "Disk available at project root: "
        f"free={usage.free / (1024**3):.2f} GiB total={usage.total / (1024**3):.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
