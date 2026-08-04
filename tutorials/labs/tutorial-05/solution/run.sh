#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${MCORE_RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="tutorials/runs/tutorial-05/${RUN_ID}"
EVIDENCE_ROOT="${MCORE_EVIDENCE_ROOT:-tutorials/runs}"
# Importing torch.distributed.checkpoint can initialize Inductor's compile
# pool.  Bound it per rank so an 8-rank lab does not spawn 8 x CPU-count
# workers before touching the tiny teaching checkpoint.
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"

if [[ "${MCORE_SKIP_CHECKPOINT_LAB:-0}" != "1" ]]; then
  torchrun --standalone --nproc-per-node=8 -m mcore_lab.checkpoint_lab \
    --run-dir "${RUN_DIR}" \
    --evidence "${EVIDENCE_ROOT}/tutorial-05/run-manifest.json"
fi

torchrun --standalone --nproc-per-node=8 -m pytest -q \
  Megatron-LM/tests/unit_tests/dist_checkpointing/test_serialization.py \
  -k 'partition_change_save_load'

torchrun --standalone --nproc-per-node=8 -m pytest -q \
  Megatron-LM/tests/unit_tests/dist_checkpointing/models/test_gpt_model.py

torchrun --standalone --nproc-per-node=1 -m mcore_lab.rerun_lab

python -m mcore_lab.acceptance \
  --tutorial 05-checkpoint-recovery \
  --evidence "${EVIDENCE_ROOT}/tutorial-05/acceptance.json" \
  --check 'cross-topology async save/load and corrupt shard rejection passed' \
  --check 'upstream partition-change and GPT checkpoint tests passed' \
  --check 'transient NaN rerun requested last-good checkpoint and controlled exit 17' \
  --require "${EVIDENCE_ROOT}/tutorial-05/run-manifest.json"
