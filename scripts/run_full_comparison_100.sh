#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_JSONL="${1:-data/i2ebench/subsets/i2ebench_100.jsonl}"
LORA_PATH="${2:-outputs/lora_checkpoints/ip2p_lora_r8/latest}"
NUM_CANDIDATES="${NUM_CANDIDATES:-4}"
NUM_GRID_SAMPLES="${NUM_GRID_SAMPLES:-20}"
NUM_GRID_PAGES="${NUM_GRID_PAGES:-5}"
LOG_FILE="${PROJECT_ROOT}/logs/full_comparison_100.log"

mkdir -p "${PROJECT_ROOT}/logs"

{
  echo "================================================================================"
  echo "Full 100-sample comparison started: $(date -Is)"
  echo "Input: ${INPUT_JSONL}"
  echo "LoRA: ${LORA_PATH}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  echo "================================================================================"

  cd "${PROJECT_ROOT}"
  source activate cat-sam || true
  CAT_SAM_PYTHON="${CAT_SAM_PYTHON:-/home/mil/ruan/.pyenv/versions/anaconda3-2019.07/envs/cat-sam/bin/python}"
  if [ ! -x "${CAT_SAM_PYTHON}" ]; then
    echo "cat-sam python not found: ${CAT_SAM_PYTHON}"
    exit 2
  fi

  "${CAT_SAM_PYTHON}" scripts/check_environment.py
  nvidia-smi

  "${CAT_SAM_PYTHON}" scripts/run_ip2p_baseline.py \
    --config configs/instructpix2pix_baseline.yaml \
    --input "${INPUT_JSONL}" \
    --out outputs/ip2p_baseline_100

  "${CAT_SAM_PYTHON}" scripts/run_i2e_preserve.py \
    --config configs/i2e_preserve.yaml \
    --input "${INPUT_JSONL}" \
    --out outputs/i2e_preserve_100 \
    --num_candidates "${NUM_CANDIDATES}"

  "${CAT_SAM_PYTHON}" scripts/run_ip2p_lora_i2ebench.py \
    --config configs/lora_eval_i2ebench.yaml \
    --input "${INPUT_JSONL}" \
    --lora_path "${LORA_PATH}" \
    --out outputs/lora_eval/ip2p_lora_fixed_100

  "${CAT_SAM_PYTHON}" scripts/run_ip2p_lora_rerank_i2ebench.py \
    --config configs/lora_eval_i2ebench.yaml \
    --input "${INPUT_JSONL}" \
    --lora_path "${LORA_PATH}" \
    --out outputs/lora_eval/ip2p_lora_rerank_100 \
    --num_candidates "${NUM_CANDIDATES}"

  "${CAT_SAM_PYTHON}" scripts/compare_step2_step3.py \
    --input "${INPUT_JSONL}" \
    --methods \
      outputs/ip2p_baseline_100 \
      outputs/i2e_preserve_100 \
      outputs/lora_eval/ip2p_lora_fixed_100 \
      outputs/lora_eval/ip2p_lora_rerank_100 \
    --out-dir outputs/lora_reports/step2_step3_100

  GRID_ARGS=()
  for PAGE in $(seq 1 "${NUM_GRID_PAGES}"); do
    START_INDEX=$(( (PAGE - 1) * NUM_GRID_SAMPLES + 1 ))
    GRID_PATH="outputs/lora_reports/qualitative_grid_step2_step3_100_page${PAGE}.png"
    "${CAT_SAM_PYTHON}" scripts/make_qualitative_grid.py \
      --input "${INPUT_JSONL}" \
      --methods \
        outputs/ip2p_baseline_100 \
        outputs/i2e_preserve_100 \
        outputs/lora_eval/ip2p_lora_fixed_100 \
        outputs/lora_eval/ip2p_lora_rerank_100 \
      --start_index "${START_INDEX}" \
      --num_samples "${NUM_GRID_SAMPLES}" \
      --out "${GRID_PATH}"
    GRID_ARGS+=("${GRID_PATH}")
  done

  "${CAT_SAM_PYTHON}" scripts/export_i2ebench_format.py \
    --method-dir outputs/lora_eval/ip2p_lora_rerank_100 \
    --method-name ip2p_lora_rerank \
    --i2ebench-root data/i2ebench/EditBench

  "${CAT_SAM_PYTHON}" scripts/package_github_results.py \
    --summary outputs/lora_reports/step2_step3_100/step2_step3_comparison.csv \
    --category outputs/lora_reports/step2_step3_100/category_comparison.csv \
    --grids "${GRID_ARGS[@]}" \
    --out docs/results.md

  echo "================================================================================"
  echo "Full 100-sample comparison completed: $(date -Is)"
  echo "================================================================================"
} 2>&1 | tee -a "${LOG_FILE}"
