#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${MCORE_TUTORIAL_DATA_DIR:-tutorials/data/wiki-zh}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
# Full-context and one-token decoding use different GEMM shapes. Disable the
# NGC image's forced TF32 override so the 1e-4 check measures cache semantics
# rather than shape-dependent TF32 rounding.
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
torchrun --standalone --nproc-per-node=1 -m mcore_lab.inference_lab \
  --tokenizer "${DATA_DIR}/mcore_zh.model" \
  --evidence "${EVIDENCE_ROOT}/tutorial-06/inference.json"

RUN_ID="${MCORE_RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
torchrun --standalone --nproc-per-node=1 -m mcore_lab.quantize_lab \
  --output-dir "tutorials/runs/tutorial-06/modelopt-${RUN_ID}" \
  --evidence "${EVIDENCE_ROOT}/tutorial-06/modelopt.json"

python -m mcore_lab.acceptance \
  --tutorial 06-inference-export \
  --evidence "${EVIDENCE_ROOT}/tutorial-06/acceptance-inference.json" \
  --check 'KV cache, dynamic batching, HTTP, and ModelOpt FP8 passed' \
  --require "${EVIDENCE_ROOT}/tutorial-06/inference.json" \
  --require "${EVIDENCE_ROOT}/tutorial-06/modelopt.json"
