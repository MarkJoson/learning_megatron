#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${MCORE_RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
python -m torch.distributed.run --standalone --nproc-per-node=1 -m mcore_lab.export_lab \
  --engine-dir "tutorials/runs/tutorial-06/engine-${RUN_ID}" \
  --evidence "${EVIDENCE_ROOT}/tutorial-06/trtllm.json"

python -m mcore_lab.acceptance \
  --tutorial 06-inference-export \
  --evidence "${EVIDENCE_ROOT}/tutorial-06/acceptance-export.json" \
  --check 'TensorRT-LLM engine build, ModelRunner execution, and first-token parity passed' \
  --require "${EVIDENCE_ROOT}/tutorial-06/trtllm.json"
