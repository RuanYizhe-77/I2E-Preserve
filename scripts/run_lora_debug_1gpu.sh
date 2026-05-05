#!/usr/bin/env bash
set -u
set -o pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${PROJECT_ROOT}/logs/lora_debug.log"
mkdir -p "${PROJECT_ROOT}/logs"

{
  echo "================================================================================"
  echo "LoRA debug run started: $(date -Is)"
  echo "Project: ${PROJECT_ROOT}"
  echo "================================================================================"
  cd "${PROJECT_ROOT}"
  source activate cat-sam
  CAT_SAM_PYTHON="${CAT_SAM_PYTHON:-/home/mil/ruan/.pyenv/versions/anaconda3-2019.07/envs/cat-sam/bin/python}"
  if [ ! -x "${CAT_SAM_PYTHON}" ]; then
    echo "cat-sam python not found: ${CAT_SAM_PYTHON}"
    exit 2
  fi
  "${CAT_SAM_PYTHON}" scripts/check_environment.py
  nvidia-smi

  if [ ! -f data/magicbrush/subsets/magicbrush_train_20.jsonl ]; then
    "${CAT_SAM_PYTHON}" scripts/prepare_magicbrush_subset.py \
      --split train \
      --max_samples 20 \
      --out data/magicbrush/subsets/magicbrush_train_20.jsonl
  fi

  "${CAT_SAM_PYTHON}" scripts/train_lora_instructpix2pix.py \
    --config configs/lora_train_debug.yaml \
    --train_jsonl data/magicbrush/subsets/magicbrush_train_20.jsonl \
    --output_dir outputs/lora_checkpoints/debug \
    --max_train_steps 10 \
    --debug

  "${CAT_SAM_PYTHON}" scripts/run_ip2p_lora_i2ebench.py \
    --config configs/lora_eval_i2ebench.yaml \
    --input data/i2ebench/subsets/i2ebench_20.jsonl \
    --lora_path outputs/lora_checkpoints/debug/latest \
    --out outputs/lora_eval/debug_fixed \
    --limit 1

  echo "LoRA debug run finished: $(date -Is)"
} 2>&1 | tee -a "${LOG_FILE}"
