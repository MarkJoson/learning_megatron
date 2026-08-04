#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM"
TARGET="${1:-}"

if [[ -z "${TARGET}" || "${TARGET}" != /tmp/mcore-v010-tutorial.* ]]; then
  echo "refusing to remove a path outside /tmp/mcore-v010-tutorial.*" >&2
  exit 2
fi
git -C "${SOURCE_ROOT}" worktree list --porcelain | rg -F "worktree ${TARGET}" >/dev/null || {
  echo "not a registered tutorial worktree: ${TARGET}" >&2
  exit 2
}
git -C "${SOURCE_ROOT}" worktree remove "${TARGET}"
