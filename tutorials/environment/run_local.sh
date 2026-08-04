#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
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

docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  "${docker_env[@]}" \
  -v "${WORKSPACE_ROOT}:/workspace" -w /workspace "${IMAGE}" "$@"
