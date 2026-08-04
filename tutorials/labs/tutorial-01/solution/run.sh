#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${MCORE_TUTORIAL_DATA_DIR:-tutorials/data/wiki-zh}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
MODE="${1:-full}"

if [[ "${MODE}" == "fixture" ]]; then
  python -m mcore_lab.data --data-dir "${DATA_DIR}" fixture
else
  python -m mcore_lab.data --data-dir "${DATA_DIR}" sample --max-docs 4096 --scan-docs 8192
fi
python -m mcore_lab.data --data-dir "${DATA_DIR}" train-tokenizer --vocab-size 8000
python -m mcore_lab.data --data-dir "${DATA_DIR}" build-index
python -m mcore_lab.data --data-dir "${DATA_DIR}" verify \
  --evidence "${EVIDENCE_ROOT}/tutorial-01/run-manifest.json"
python -m mcore_lab.data --data-dir "${DATA_DIR}" verify-gpt --sequence-length 128

python -m mcore_lab.acceptance \
  --tutorial 01-data-product \
  --evidence "${EVIDENCE_ROOT}/tutorial-01/acceptance.json" \
  --check 'manifest, tokenizer, IndexedDataset, and GPTDataset checks passed' \
  --require "${EVIDENCE_ROOT}/tutorial-01/run-manifest.json"
