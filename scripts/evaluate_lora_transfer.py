#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate LoRA transfer outputs with local proxy metrics.")
    parser.add_argument("--input", default="data/i2ebench/subsets/i2ebench_100.jsonl")
    parser.add_argument("--methods", nargs="+", default=["outputs/lora_eval/ip2p_lora_fixed", "outputs/lora_eval/ip2p_lora_rerank"])
    parser.add_argument("--out", default="outputs/lora_eval/metrics/lora_transfer_metrics.csv")
    parser.add_argument("--config", default="configs/lora_eval_i2ebench.yaml")
    args = parser.parse_args()
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate_local_metrics.py"),
        "--input",
        args.input,
        "--methods",
        *args.methods,
        "--out",
        args.out,
        "--config",
        args.config,
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
