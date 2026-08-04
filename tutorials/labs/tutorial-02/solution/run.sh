#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${MCORE_TUTORIAL_DATA_DIR:-tutorials/data/wiki-zh}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
torchrun --standalone --nproc-per-node=1 -m mcore_lab.train \
  --data-prefix "${DATA_DIR}/wikipedia_zh_text_document" \
  --tokenizer "${DATA_DIR}/mcore_zh.model" \
  --steps 200 --micro-batch-size 4 --sequence-length 128 \
  --layers 2 --hidden-size 128 --attention-heads 4 \
  --assert-loss-drop --evidence "${EVIDENCE_ROOT}/tutorial-02/run-manifest.json"
