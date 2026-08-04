#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
TARGET="${1:-all}"
TRAIN_IMAGE="learning-megatron:train-v0.10"
EXPORT_IMAGE="learning-megatron:export-v0.10"

build_train() {
  docker build -f "${SCRIPT_DIR}/Dockerfile.train" -t "${TRAIN_IMAGE}" "${WORKSPACE_ROOT}"
}

build_export() {
  docker build -f "${SCRIPT_DIR}/Dockerfile.export" -t "${EXPORT_IMAGE}" "${WORKSPACE_ROOT}"
}

case "${TARGET}" in
  train) build_train ;;
  export) build_export ;;
  all) build_train; build_export ;;
  *) echo "usage: $0 [train|export|all]" >&2; exit 2 ;;
esac

python "${SCRIPT_DIR}/lock_images.py" --output "${SCRIPT_DIR}/images.lock.json"
