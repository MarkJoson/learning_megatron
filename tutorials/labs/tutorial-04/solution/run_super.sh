#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${MCORE_TUTORIAL_DATA_DIR:-tutorials/data/wiki-zh}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
torchrun --standalone --nproc-per-node=8 -m mcore_lab.train \
  --data-prefix "${DATA_DIR}/wikipedia_zh_text_document" \
  --tokenizer "${DATA_DIR}/mcore_zh.model" \
  --steps 2 --micro-batch-size 1 --sequence-length 128 \
  --layers 2 --hidden-size 128 --attention-heads 4 \
  --bf16 --transformer-engine --num-experts 8 --moe-topk 2 \
  --ep 4 --expert-tp 2 --grouped-gemm --disable-bias-linear \
  --tutorial-name 04-model-plugins \
  --evidence "${EVIDENCE_ROOT}/tutorial-04/moe-ep4-etp2.json"

torchrun --standalone --nproc-per-node=2 -m pytest -q \
  Megatron-LM/tests/unit_tests/transformer/moe/test_upcycling.py

torchrun --standalone --nproc-per-node=8 -m pytest -q \
  Megatron-LM/tests/unit_tests/models/test_llava_model.py::TestLLaVAModelTokenParallel::test_process_embedding_token_parallel \
  Megatron-LM/tests/unit_tests/models/test_llava_model.py::test_llava_model_parallelism

python -m mcore_lab.acceptance \
  --tutorial 04-model-plugins \
  --evidence "${EVIDENCE_ROOT}/tutorial-04/acceptance-super.json" \
  --check '8-rank EP4/ETP2 grouped-GEMM MoE passed' \
  --check 'dense-to-MoE upcycling tests passed' \
  --check 'LLaVA TP/CP topology tests passed on 8 ranks' \
  --require "${EVIDENCE_ROOT}/tutorial-04/moe-ep4-etp2.json"
