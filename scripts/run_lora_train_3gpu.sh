#!/usr/bin/env bash
set -u
set -o pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${PROJECT_ROOT}/logs/lora_train_3gpu.log"
mkdir -p "${PROJECT_ROOT}/logs"

{
  echo "================================================================================"
  echo "LoRA 3-GPU train script started: $(date -Is)"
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

  if ! "${CAT_SAM_PYTHON}" -c "import accelerate" >/dev/null 2>&1; then
    echo "accelerate import failed in cat-sam. Install accelerate first."
    exit 2
  fi
  if [ ! -f data/magicbrush/subsets/magicbrush_train_5000.jsonl ]; then
    echo "Missing data/magicbrush/subsets/magicbrush_train_5000.jsonl"
    echo "Prepare it first:"
    echo "python scripts/prepare_magicbrush_subset.py --max_samples 5000 --out data/magicbrush/subsets/magicbrush_train_5000.jsonl"
    exit 2
  fi

  echo "If accelerate is not configured, run: accelerate config"
  "${CAT_SAM_PYTHON}" -m accelerate.commands.launch \
    --multi_gpu \
    --num_processes 3 \
    scripts/train_lora_instructpix2pix.py \
    --config configs/lora_train_magicbrush.yaml
} 2>&1 | tee -a "${LOG_FILE}"
