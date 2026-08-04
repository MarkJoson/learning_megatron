#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM"
COMMIT="7ee599a25ca15f042c1087176b73ebddb0566d02"
WORKTREE="$(mktemp -d /tmp/mcore-v010-tutorial.XXXXXX)"

git -C "${SOURCE_ROOT}" worktree add --detach "${WORKTREE}" "${COMMIT}" >/dev/null
echo "${WORKTREE}"
