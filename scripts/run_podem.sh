#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/vendor/deepgate_recgnn_extractor:${PYTHONPATH:-}"

INPUT_BENCH="${1:-${PROJECT_DIR}/test/03_c17.bench}"
OUTPUT_FILE="${2:-${PROJECT_DIR}/out_patterns.txt}"
REPORT_FILE="${3:-${PROJECT_DIR}/out_report.txt}"
FAULT_FILE="${4:-}"
BACKTRACK_THRESHOLD="${5:-}"
HARD_FAULT_FILE="${6:-}"

mkdir -p "$(dirname "${OUTPUT_FILE}")"
mkdir -p "$(dirname "${REPORT_FILE}")"
if [[ -n "${HARD_FAULT_FILE}" ]]; then
  mkdir -p "$(dirname "${HARD_FAULT_FILE}")"
fi

cd "${PROJECT_DIR}"

echo "[PodemQuest] Project directory: ${PROJECT_DIR}"
echo "[PodemQuest] Input bench: ${INPUT_BENCH}"
echo "[PodemQuest] Output file: ${OUTPUT_FILE}"
echo "[PodemQuest] Report file: ${REPORT_FILE}"
if [[ -n "${FAULT_FILE}" ]]; then
  echo "[PodemQuest] Fault file: ${FAULT_FILE}"
fi
if [[ -n "${BACKTRACK_THRESHOLD}" ]]; then
  echo "[PodemQuest] Backtrack threshold: ${BACKTRACK_THRESHOLD}"
fi
if [[ -n "${HARD_FAULT_FILE}" ]]; then
  echo "[PodemQuest] Hard fault output: ${HARD_FAULT_FILE}"
fi
echo "[PodemQuest] Starting PODEM run..."

cmd=(
  python -m PodemQuest.PodemQuest
  -i "${INPUT_BENCH}"
  -o "${OUTPUT_FILE}"
  -r "${REPORT_FILE}"
  -a advanced
)

if [[ -n "${FAULT_FILE}" ]]; then
  cmd+=(-f "${FAULT_FILE}")
fi
if [[ -n "${BACKTRACK_THRESHOLD}" ]]; then
  cmd+=(--backtrack_threshold "${BACKTRACK_THRESHOLD}")
fi
if [[ -n "${HARD_FAULT_FILE}" ]]; then
  cmd+=(--hard_fault_file "${HARD_FAULT_FILE}")
fi

"${cmd[@]}"

echo "[PodemQuest] PODEM run finished."
