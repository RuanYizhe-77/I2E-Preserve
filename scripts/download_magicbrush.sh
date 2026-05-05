#!/usr/bin/env bash
set -u
set -o pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${PROJECT_ROOT}/logs"
LOG_FILE="${LOG_DIR}/download_magicbrush.log"
DATA_DIR="${PROJECT_ROOT}/data/magicbrush"
mkdir -p "${LOG_DIR}" "${DATA_DIR}"

{
  echo "================================================================================"
  echo "Log started: $(date -Is)"
  echo "Log file: ${LOG_FILE}"
  echo "Command: $0 $*"
  echo "================================================================================"
  echo "MagicBrush target: ${DATA_DIR}"
  echo "Preferred public dataset: https://huggingface.co/datasets/osunlp/MagicBrush"
  echo ""

  if command -v huggingface-cli >/dev/null 2>&1; then
    echo "huggingface-cli found. Attempting dataset download into ${DATA_DIR}/hf_snapshot"
    mkdir -p "${DATA_DIR}/hf_snapshot"
    huggingface-cli download osunlp/MagicBrush \
      --repo-type dataset \
      --local-dir "${DATA_DIR}/hf_snapshot" \
      --local-dir-use-symlinks False
    status=$?
    if [ "${status}" -eq 0 ]; then
      echo "MagicBrush download completed."
      exit 0
    fi
    echo "WARNING: huggingface-cli download failed with status ${status}."
  else
    echo "huggingface-cli not found."
  fi

  echo ""
  echo "Manual instructions:"
  echo "1. Install datasets/huggingface_hub in cat-sam if needed:"
  echo "   pip install datasets huggingface_hub"
  echo "2. Download/cache MagicBrush with:"
  echo "   python -c \"from datasets import load_dataset; load_dataset('osunlp/MagicBrush')\""
  echo "3. Or use:"
  echo "   huggingface-cli download osunlp/MagicBrush --repo-type dataset --local-dir data/magicbrush/hf_snapshot"
  echo "4. Then run:"
  echo "   python scripts/prepare_magicbrush_subset.py --max_samples 1000 --out data/magicbrush/subsets/magicbrush_train_1000.jsonl"
  echo ""
  echo "The full dataset is large; debug training only needs a tiny subset."
  exit 2
} 2>&1 | tee -a "${LOG_FILE}"
