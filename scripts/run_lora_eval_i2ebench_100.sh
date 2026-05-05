#!/usr/bin/env bash
set -u
set -o pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${PROJECT_ROOT}/logs/lora_eval_i2ebench_100.log"
LORA_PATH="${1:-outputs/lora_checkpoints/ip2p_lora_r8/latest}"
INPUT_JSONL="${2:-data/i2ebench/subsets/i2ebench_100.jsonl}"
mkdir -p "${PROJECT_ROOT}/logs"

{
  echo "================================================================================"
  echo "LoRA I2EBench eval started: $(date -Is)"
  echo "LoRA path: ${LORA_PATH}"
  echo "Input: ${INPUT_JSONL}"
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

  "${CAT_SAM_PYTHON}" scripts/run_ip2p_lora_i2ebench.py \
    --config configs/lora_eval_i2ebench.yaml \
    --input "${INPUT_JSONL}" \
    --lora_path "${LORA_PATH}" \
    --out outputs/lora_eval/ip2p_lora_fixed

  "${CAT_SAM_PYTHON}" scripts/run_ip2p_lora_rerank_i2ebench.py \
    --config configs/lora_eval_i2ebench.yaml \
    --input "${INPUT_JSONL}" \
    --lora_path "${LORA_PATH}" \
    --out outputs/lora_eval/ip2p_lora_rerank \
    --num_candidates 4

  "${CAT_SAM_PYTHON}" scripts/evaluate_lora_transfer.py \
    --input "${INPUT_JSONL}" \
    --methods outputs/lora_eval/ip2p_lora_fixed outputs/lora_eval/ip2p_lora_rerank \
    --out outputs/lora_eval/metrics/lora_transfer_metrics.csv

  "${CAT_SAM_PYTHON}" scripts/make_qualitative_grid.py \
    --input "${INPUT_JSONL}" \
    --methods outputs/lora_eval/ip2p_lora_fixed outputs/lora_eval/ip2p_lora_rerank \
    --out outputs/lora_reports/qualitative_grid_lora_100.png
} 2>&1 | tee -a "${LOG_FILE}"
