#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM/megatron/core"
REPOWIKI="${WORKSPACE_ROOT}/.venvs/repowiki/bin/repowiki"
MARKDOWN_ROOT="${WORKSPACE_ROOT}/artifacts/repowiki/markdown"
HTML_ROOT="${WORKSPACE_ROOT}/artifacts/repowiki/html"

if [[ -z "${DEEPSEEK_API_KEY:-}" && -f "${WORKSPACE_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${WORKSPACE_ROOT}/.env"
  set +a
fi

[[ -n "${DEEPSEEK_API_KEY:-}" ]] || {
  echo "错误：请先导出 DEEPSEEK_API_KEY；密钥只会从环境读取。" >&2
  echo "示例：DEEPSEEK_API_KEY=... ./tooling/generate_repowiki.sh" >&2
  exit 2
}
[[ -x "${REPOWIKI}" ]] || {
  echo "错误：RepoWiki 尚未安装，请先运行 tooling/bootstrap_tools.sh。" >&2
  exit 1
}

mkdir -p "${MARKDOWN_ROOT}" "${HTML_ROOT}"

"${REPOWIKI}" scan "${SOURCE_ROOT}" \
  --output "${MARKDOWN_ROOT}" --format markdown --lang zh --model deepseek
"${REPOWIKI}" scan "${SOURCE_ROOT}" \
  --output "${HTML_ROOT}" --format html --lang zh --model deepseek

"${SCRIPT_DIR}/generate_repowiki_focus.sh"

# RepoWiki 0.2.0 can truncate the JSON response for these three large modules.
# Keep the whole-repository navigation useful by linking to the focused scans.
for module_name in datasets models transformer; do
  install -m 0644 \
    "${SCRIPT_DIR}/repowiki-placeholders/${module_name}.md" \
    "${MARKDOWN_ROOT}/modules/${module_name}.md"
done
for page_name in _sidebar dependencies; do
  install -m 0644 \
    "${SCRIPT_DIR}/repowiki-placeholders/${page_name}.md" \
    "${MARKDOWN_ROOT}/${page_name}.md"
done
