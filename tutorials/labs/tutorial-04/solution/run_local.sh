#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${MCORE_TUTORIAL_DATA_DIR:-tutorials/data/wiki-zh}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"

for kind in plugin fp8 bert t5 mamba; do
  torchrun --standalone --nproc-per-node=1 -m mcore_lab.model_lab "${kind}" \
    --evidence "${EVIDENCE_ROOT}/tutorial-04/${kind}.json"
done

for feature in recompute cuda_graph; do
  feature_args=(--recompute)
  [[ "${feature}" == "cuda_graph" ]] && feature_args=(--cuda-graph)
  torchrun --standalone --nproc-per-node=1 -m mcore_lab.train \
    --data-prefix "${DATA_DIR}/wikipedia_zh_text_document" \
    --tokenizer "${DATA_DIR}/mcore_zh.model" \
    --steps 2 --micro-batch-size 1 --sequence-length 128 \
    --layers 2 --hidden-size 128 --attention-heads 4 \
    --bf16 --transformer-engine "${feature_args[@]}" \
    --tutorial-name 04-model-plugins \
    --evidence "${EVIDENCE_ROOT}/tutorial-04/${feature}.json"
done

WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 MASTER_ADDR=localhost MASTER_PORT=29544 pytest -q \
  -m "not internal" \
  Megatron-LM/tests/unit_tests/transformer/test_attention_packed_seq.py \
  Megatron-LM/tests/unit_tests/transformer/test_multi_latent_attention.py \
  Megatron-LM/tests/unit_tests/fusions/test_torch_softmax.py \
  Megatron-LM/tests/unit_tests/data/test_multimodal_dataset.py \
  Megatron-LM/tests/unit_tests/models/test_clip_vit_model.py \
  Megatron-LM/tests/unit_tests/models/test_llava_model.py \
  Megatron-LM/tests/unit_tests/dist_checkpointing/models/test_retro_model.py

python -m mcore_lab.acceptance \
  --tutorial 04-model-plugins \
  --evidence "${EVIDENCE_ROOT}/tutorial-04/acceptance-local.json" \
  --check 'plugin, FP8, BERT, T5, and Mamba forward/backward passed' \
  --check 'recompute, CUDA graph, packed sequence, MLA, fusion, multimodal, LLaVA, and RETRO tests passed' \
  --require "${EVIDENCE_ROOT}/tutorial-04/plugin.json" \
  --require "${EVIDENCE_ROOT}/tutorial-04/cuda_graph.json"
