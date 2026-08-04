#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
REMOTE_ROOT="${MCORE_SUPER_ROOT:-/home/szh/Research/LearningMegatron_mcore_v010}"
IMAGE="${MCORE_TUTORIAL_IMAGE:-learning-megatron:train-v0.10}"

if [[ "$#" -eq 0 ]]; then
  echo "usage: $0 COMMAND [ARG ...]" >&2
  exit 2
fi

docker_env=()
for variable in MCORE_TUTORIAL_DATA_DIR MCORE_EVIDENCE_ROOT MCORE_RUN_ID; do
  if [[ -n "${!variable:-}" ]]; then
    docker_env+=(-e "${variable}=${!variable}")
  fi
done

EXPECTED_COMMIT="7ee599a25ca15f042c1087176b73ebddb0566d02"
ACTUAL_COMMIT="$(git -C "${WORKSPACE_ROOT}/Megatron-LM" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${EXPECTED_COMMIT}" ]]; then
  echo "Megatron-LM commit mismatch: ${ACTUAL_COMMIT}" >&2
  exit 1
fi

ssh super mkdir -p "${REMOTE_ROOT}"
rsync -az \
  --exclude '.env' --exclude '.git' --exclude '.codegraph' \
  --exclude '.cache' --exclude '.venvs' --exclude 'tutorials/runs' \
  "${WORKSPACE_ROOT}/Megatron-LM" "${WORKSPACE_ROOT}/tutorials" \
  "super:${REMOTE_ROOT}/"
ssh -t super docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  "${docker_env[@]}" \
  -v "${REMOTE_ROOT}:/workspace" -w /workspace "${IMAGE}" "$@"
