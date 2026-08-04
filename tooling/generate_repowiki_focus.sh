#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM/megatron/core"
REPOWIKI="${WORKSPACE_ROOT}/.venvs/repowiki/bin/repowiki"
FOCUSED_ROOT="${WORKSPACE_ROOT}/artifacts/repowiki/focused"

if [[ -z "${DEEPSEEK_API_KEY:-}" && -f "${WORKSPACE_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${WORKSPACE_ROOT}/.env"
  set +a
fi

[[ -n "${DEEPSEEK_API_KEY:-}" ]] || {
  echo "错误：请在 .env 中配置或导出 DEEPSEEK_API_KEY。" >&2
  exit 2
}

if (( $# > 0 )); then
  focused_modules=("$@")
else
  focused_modules=(datasets models transformer)
fi

for module_name in "${focused_modules[@]}"; do
  case "${module_name}" in
    datasets|models|transformer) ;;
    *)
      echo "错误：不支持的聚焦模块：${module_name}" >&2
      exit 2
      ;;
  esac
  module_source="${SOURCE_ROOT}/${module_name}"
  markdown_output="${FOCUSED_ROOT}/${module_name}/markdown"
  html_output="${FOCUSED_ROOT}/${module_name}/html"
  mkdir -p "${markdown_output}" "${html_output}"

  "${REPOWIKI}" scan "${module_source}" \
    --output "${markdown_output}" --format markdown --lang zh --model deepseek
  "${REPOWIKI}" scan "${module_source}" \
    --output "${html_output}" --format html --lang zh --model deepseek
done
