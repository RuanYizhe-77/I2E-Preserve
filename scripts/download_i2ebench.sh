#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${I2E_DATA_ROOT:-${PROJECT_ROOT}/data/i2ebench}"
LOG_DIR="${PROJECT_ROOT}/logs"
LOG_FILE="${LOG_DIR}/download_i2ebench.log"

mkdir -p "${DATA_ROOT}" "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

OFFICIAL_REPO="https://github.com/cocoshe/I2EBench.git"
OFFICIAL_DATASET_URL="https://drive.google.com/file/d/1bfntezJ5lMXNiYomLFPsBMB4cCoXMJ-C/view?usp=drive_link"
OFFICIAL_DATASET_ID="1bfntezJ5lMXNiYomLFPsBMB4cCoXMJ-C"
REPO_DIR="${DATA_ROOT}/official_repo"
DOWNLOAD_FILE="${DATA_ROOT}/i2ebench_google_drive_download"
EXTRACT_DIR="${DATA_ROOT}/extracted"

echo "================================================================================"
echo "I2EBench download started: $(date -Is)"
echo "Project root: ${PROJECT_ROOT}"
echo "Data root: ${DATA_ROOT}"
echo "Log file: ${LOG_FILE}"
echo "Official repo: ${OFFICIAL_REPO}"
echo "Official dataset URL: ${OFFICIAL_DATASET_URL}"
echo "================================================================================"

count_images() {
  find "${DATA_ROOT}" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.bmp" -o -iname "*.webp" -o -iname "*.tif" -o -iname "*.tiff" \) 2>/dev/null | wc -l
}

count_editdata_images() {
  local editdata_dir
  editdata_dir="$(first_editdata)"
  if [[ -z "${editdata_dir}" ]]; then
    echo 0
    return
  fi
  find "${editdata_dir}" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o -iname "*.bmp" -o -iname "*.webp" -o -iname "*.tif" -o -iname "*.tiff" \) 2>/dev/null | wc -l
}

count_metadata() {
  find "${DATA_ROOT}" -type f \( -iname "*.json" -o -iname "*.jsonl" -o -iname "*.csv" -o -iname "*.tsv" \) 2>/dev/null | wc -l
}

first_editdata() {
  find "${DATA_ROOT}" -type d -name EditData -print -quit 2>/dev/null || true
}

print_manual_download() {
  cat <<EOF

Manual download required.

1. Open the official I2EBench dataset URL:
   ${OFFICIAL_DATASET_URL}
2. Download the archive from Google Drive.
3. Copy the downloaded archive into:
   ${DATA_ROOT}
4. Extract it so that an EditData directory is visible somewhere under:
   ${DATA_ROOT}
5. Re-run:
   python scripts/inspect_i2ebench.py --root data/i2ebench
   python scripts/prepare_i2ebench_subset.py --root data/i2ebench --make-defaults

If you want automated Google Drive download, install gdown in the active environment:
   pip install gdown

EOF
}

extract_download() {
  local archive="$1"
  mkdir -p "${EXTRACT_DIR}"
  local file_desc
  file_desc="$(file -b "${archive}" || true)"
  echo "Downloaded file type: ${file_desc}"

  if [[ "${file_desc}" == *"Zip archive"* ]]; then
    unzip -n "${archive}" -d "${EXTRACT_DIR}"
  elif [[ "${file_desc}" == *"gzip compressed"* || "${file_desc}" == *"tar archive"* || "${archive}" == *.tar || "${archive}" == *.tar.gz || "${archive}" == *.tgz ]]; then
    tar -xf "${archive}" -C "${EXTRACT_DIR}"
  else
    echo "Could not infer archive type. Leaving file at ${archive}."
  fi
}

echo ""
echo "Step 1: cloning/updating official repository reference."
if [[ -d "${REPO_DIR}/.git" ]]; then
  echo "Official repository already exists at ${REPO_DIR}; pulling latest default branch."
  if ! git -C "${REPO_DIR}" pull --ff-only; then
    echo "WARNING: git pull failed. Continuing with existing local copy."
  fi
else
  if ! git clone --depth 1 "${OFFICIAL_REPO}" "${REPO_DIR}"; then
    echo "WARNING: git clone failed. This is usually a network or GitHub access issue."
  fi
fi

EDITDATA_DIR="$(first_editdata)"
IMAGE_COUNT="$(count_images | tr -d ' ')"
EDITDATA_IMAGE_COUNT="$(count_editdata_images | tr -d ' ')"
META_COUNT="$(count_metadata | tr -d ' ')"
echo ""
echo "Current verification after repo step:"
echo "  EditData: ${EDITDATA_DIR:-not found}"
echo "  images: ${IMAGE_COUNT}"
echo "  EditData images: ${EDITDATA_IMAGE_COUNT}"
echo "  metadata: ${META_COUNT}"

if [[ -n "${EDITDATA_DIR}" && "${EDITDATA_IMAGE_COUNT}" -gt 0 ]]; then
  echo "I2EBench image data appears to be present. Skipping Google Drive archive download."
else
  echo ""
  echo "Step 2: trying official Google Drive dataset download."
  if command -v gdown >/dev/null 2>&1; then
    echo "gdown found. Downloading official dataset file id ${OFFICIAL_DATASET_ID}."
    if gdown --fuzzy "${OFFICIAL_DATASET_URL}" -O "${DOWNLOAD_FILE}"; then
      extract_download "${DOWNLOAD_FILE}"
    else
      echo "WARNING: gdown failed. The file may require browser confirmation or Google account access."
      print_manual_download
    fi
  else
    echo "gdown is not installed in the active environment."
    print_manual_download
  fi
fi

EDITDATA_DIR="$(first_editdata)"
IMAGE_COUNT="$(count_images | tr -d ' ')"
EDITDATA_IMAGE_COUNT="$(count_editdata_images | tr -d ' ')"
META_COUNT="$(count_metadata | tr -d ' ')"

echo ""
echo "Final verification:"
echo "  EditData: ${EDITDATA_DIR:-not found}"
echo "  images: ${IMAGE_COUNT}"
echo "  EditData images: ${EDITDATA_IMAGE_COUNT}"
echo "  metadata: ${META_COUNT}"

if [[ -z "${EDITDATA_DIR}" || "${EDITDATA_IMAGE_COUNT}" -eq 0 ]]; then
  echo "I2EBench dataset verification did not succeed."
  print_manual_download
  exit 2
fi

echo "I2EBench dataset verification succeeded."
exit 0
