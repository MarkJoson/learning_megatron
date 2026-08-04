#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM/megatron/core"
OUTPUT_ROOT="${WORKSPACE_ROOT}/artifacts/codewiki"
CODEWIKI="${WORKSPACE_ROOT}/.venvs/codewiki/bin/codewiki"
TIKTOKEN_CACHE_ROOT="${WORKSPACE_ROOT}/.cache/tiktoken"

[[ -d "${SOURCE_ROOT}" ]] || {
  echo "错误：找不到 Megatron Core 源码：${SOURCE_ROOT}" >&2
  exit 1
}
[[ -x "${CODEWIKI}" ]] || {
  echo "错误：CodeWiki 尚未安装，请先运行 tooling/bootstrap_tools.sh。" >&2
  exit 1
}

mkdir -p "${OUTPUT_ROOT}" "${TIKTOKEN_CACHE_ROOT}"
cd "${SOURCE_ROOT}"

codewiki_args=("$@")
if [[ -f "${OUTPUT_ROOT}/module_tree.json" ]]; then
  has_update=false
  for arg in "${codewiki_args[@]}"; do
    [[ "${arg}" == "--update" ]] && has_update=true
  done
  if [[ "${has_update}" == false ]]; then
    codewiki_args+=(--update)
  fi
fi

env TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_ROOT}" "${CODEWIKI}" generate \
  --output "${OUTPUT_ROOT}" \
  --github-pages \
  --doc-type developer \
  --include '*.py' \
  --exclude '__pycache__,*.pyc' \
  --max-depth 3 \
  --instructions '请使用简体中文撰写，代码标识符保留英文。围绕 Megatron Core v0.10，先解释设计动机，再解释实现；明确张量形状、进程组、通信原语和流水线时序；为每个模块给出入口符号、关键调用关系、易错点与建议阅读顺序。不要把 legacy 目录的实现混入 MCore 主线。' \
  --verbose \
  "${codewiki_args[@]}"

"${WORKSPACE_ROOT}/.venvs/codewiki/bin/python" \
  "${SCRIPT_DIR}/rebuild_codewiki_html.py" "${OUTPUT_ROOT}" "${SOURCE_ROOT}"
