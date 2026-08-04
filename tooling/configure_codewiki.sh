#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CODEWIKI="${WORKSPACE_ROOT}/.venvs/codewiki/bin/codewiki"
TIKTOKEN_CACHE_ROOT="${WORKSPACE_ROOT}/.cache/tiktoken"

[[ -x "${CODEWIKI}" ]] || {
  echo "错误：CodeWiki 尚未安装，请先运行 tooling/bootstrap_tools.sh。" >&2
  exit 1
}

command -v codex >/dev/null 2>&1 || {
  echo "错误：找不到 codex CLI。" >&2
  exit 1
}

codex login status
mkdir -p "${TIKTOKEN_CACHE_ROOT}"

env TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_ROOT}" "${CODEWIKI}" config set \
  --provider codex \
  --main-model gpt-5.6-sol \
  --cluster-model gpt-5.6-sol \
  --max-depth 3

env TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_ROOT}" \
  "${CODEWIKI}" config validate --quick --verbose
