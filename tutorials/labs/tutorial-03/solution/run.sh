#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${MCORE_TUTORIAL_DATA_DIR:-tutorials/data/wiki-zh}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
[[ -f "${DATA_DIR}/wikipedia_zh_text_document.idx" ]] || {
  echo "missing tutorial-01 indexed dataset: ${DATA_DIR}" >&2
  exit 1
}

run_case() {
  local name="$1"
  shift
  torchrun --standalone --nproc-per-node=8 -m mcore_lab.train \
    --data-prefix "${DATA_DIR}/wikipedia_zh_text_document" \
    --tokenizer "${DATA_DIR}/mcore_zh.model" \
    --steps 2 --micro-batch-size 1 --sequence-length 128 \
    --layers 4 --hidden-size 128 --attention-heads 4 \
    --bf16 --transformer-engine --log-interval 1 \
    --tutorial-name 03-eight-gpu-parallelism \
    --evidence "${EVIDENCE_ROOT}/tutorial-03/${name}.json" "$@"
}

run_case dp8_distopt --distributed-optimizer --overlap-grad-reduce --recompute
run_case tp2_sp --tp 2 --sequence-parallel
run_case tp2_pp2 --tp 2 --pp 2 --num-microbatches 2
run_case tp2_pp2_vpp2 --tp 2 --pp 2 --virtual-pp 2 --layers 4 --num-microbatches 4
run_case tp2_cp2 --tp 2 --cp 2
run_case fsdp8 --fsdp

python -m mcore_lab.verify_topologies "${EVIDENCE_ROOT}/tutorial-03" --atol 0.2

python -m mcore_lab.acceptance \
  --tutorial 03-eight-gpu-parallelism \
  --evidence "${EVIDENCE_ROOT}/tutorial-03/acceptance.json" \
  --check 'six 8-rank topology runs completed' \
  --check 'initial losses agree within absolute tolerance 0.2' \
  --require "${EVIDENCE_ROOT}/tutorial-03/dp8_distopt.json" \
  --require "${EVIDENCE_ROOT}/tutorial-03/fsdp8.json"
