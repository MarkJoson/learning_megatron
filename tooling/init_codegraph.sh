#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM"
LOCAL_EXCLUDE="${SOURCE_ROOT}/.git/info/exclude"

command -v codegraph >/dev/null 2>&1 || {
  echo "错误：找不到 codegraph CLI。" >&2
  exit 1
}
[[ -d "${SOURCE_ROOT}/.git" ]] || {
  echo "错误：找不到 Megatron-LM Git 仓库。" >&2
  exit 1
}

if ! rg -qxF '.codegraph/' "${LOCAL_EXCLUDE}"; then
  printf '\n# Local CodeGraph index (generated for LearningMegatron).\n.codegraph/\n' \
    >> "${LOCAL_EXCLUDE}"
fi

if [[ -d "${SOURCE_ROOT}/.codegraph" ]]; then
  codegraph sync "${SOURCE_ROOT}"
else
  codegraph init -i "${SOURCE_ROOT}"
fi
codegraph status "${SOURCE_ROOT}"
