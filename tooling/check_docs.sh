#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SOURCE_ROOT="${WORKSPACE_ROOT}/Megatron-LM"
EXPECTED_COMMIT="7ee599a25ca15f042c1087176b73ebddb0566d02"

fail() {
  echo "验收失败：$*" >&2
  exit 1
}

[[ "$(git -C "${SOURCE_ROOT}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || \
  fail "Megatron-LM commit 不匹配"
[[ "$(git -C "${SOURCE_ROOT}" describe --tags --exact-match)" == "core_v0.10.0" ]] || \
  fail "Megatron-LM 不在 core_v0.10.0 标签"
[[ -z "$(git -C "${SOURCE_ROOT}" status --short)" ]] || fail "Megatron-LM 工作树不干净"

"${WORKSPACE_ROOT}/.venvs/repowiki/bin/python" -c \
  'from importlib.metadata import version; assert version("repowiki") == "0.2.0"' || \
  fail "RepoWiki 版本不匹配"
[[ "$(env TIKTOKEN_CACHE_DIR="${WORKSPACE_ROOT}/.cache/tiktoken" \
  "${WORKSPACE_ROOT}/.venvs/codewiki/bin/codewiki" --version)" == *"1.0.1"* ]] || \
  fail "CodeWiki 版本不匹配"

[[ -s "${WORKSPACE_ROOT}/learning-docs/README.md" ]] || fail "缺少中文学习路线"
[[ -d "${SOURCE_ROOT}/.codegraph" ]] || fail "缺少 CodeGraph 索引"
codegraph status "${SOURCE_ROOT}" >/dev/null || fail "CodeGraph 索引不可用"
[[ -s "${WORKSPACE_ROOT}/artifacts/codewiki/index.html" ]] || fail "缺少 CodeWiki HTML"
[[ -s "${WORKSPACE_ROOT}/artifacts/codewiki/overview.md" ]] || fail "缺少 CodeWiki overview.md"
rg -q '[一-龥]' "${WORKSPACE_ROOT}/artifacts/codewiki/overview.md" || \
  fail "CodeWiki 总览不是中文文档"

rg -q 'CACHE_SCHEMA_VERSION = "lang-v2"' \
  "${WORKSPACE_ROOT}/.venvs/repowiki/lib/python3.12/site-packages/repowiki/core/analyzer.py" || \
  fail "RepoWiki 中文缓存补丁未应用"
rg -q 'stdin=subprocess.PIPE' \
  "${WORKSPACE_ROOT}/.venvs/codewiki/lib/python3.12/site-packages/caw/providers/codex.py" || \
  fail "CodeWiki Codex stdin 补丁未应用"

while IFS=: read -r source_file link_target; do
  source_dir="${source_file%/*}"
  link_target="${link_target%%#*}"
  [[ "${source_dir}" == "${source_file}" ]] && source_dir='.'
  [[ -z "${link_target}" || "${link_target}" == http://* || \
    "${link_target}" == https://* || "${link_target}" == mailto:* || \
    "${link_target}" == /* ]] && continue
  [[ -e "${WORKSPACE_ROOT}/${source_dir}/${link_target}" ]] || \
    fail "失效的本地链接：${source_file} -> ${link_target}"
done < <(
  cd "${WORKSPACE_ROOT}"
  rg -No --replace '$1' '\]\(([^)#]+)' learning-docs tutorials README.md
)

while IFS=: read -r source_file link_target; do
  source_dir="${source_file%/*}"
  link_target="${link_target%%#*}"
  [[ -z "${link_target}" ]] && continue
  [[ -e "${WORKSPACE_ROOT}/${source_dir}/${link_target}" ]] || \
    fail "CodeWiki 失效的本地链接：${source_file} -> ${link_target}"
done < <(
  cd "${WORKSPACE_ROOT}"
  rg -No --replace '$1' '\]\(([^)#]+(?:#[^)]*)?)' artifacts/codewiki/*.md
)

if [[ -n "${DEEPSEEK_API_KEY:-}" ]] || \
  { [[ -f "${WORKSPACE_ROOT}/.env" ]] && rg -q '^DEEPSEEK_API_KEY=.+$' "${WORKSPACE_ROOT}/.env"; }; then
  find "${WORKSPACE_ROOT}/artifacts/repowiki/markdown" -type f -name '*.md' -size +0c \
    -print -quit | rg -q . || fail "缺少 RepoWiki Markdown"
  find "${WORKSPACE_ROOT}/artifacts/repowiki/html" -type f -name '*.html' -size +0c \
    -print -quit | rg -q . || fail "缺少 RepoWiki HTML"
  rg -q '[一-龥]' "${WORKSPACE_ROOT}/artifacts/repowiki/markdown/index.md" || \
    fail "RepoWiki 总览不是中文文档"
  for focused_module in datasets models transformer; do
    find "${WORKSPACE_ROOT}/artifacts/repowiki/focused/${focused_module}/markdown" \
      -type f -name '*.md' -size +100c -print -quit | rg -q . || \
      fail "缺少 RepoWiki ${focused_module} 聚焦 Markdown"
    find "${WORKSPACE_ROOT}/artifacts/repowiki/focused/${focused_module}/html" \
      -type f -name '*.html' -size +100c -print -quit | rg -q . || \
      fail "缺少 RepoWiki ${focused_module} 聚焦 HTML"
  done

  while IFS=: read -r source_file link_target; do
    source_dir="${source_file%/*}"
    link_target="${link_target%%#*}"
    [[ -z "${link_target}" || "${link_target}" == http://* || \
      "${link_target}" == https://* || "${link_target}" == mailto:* || \
      "${link_target}" == /* ]] && continue
    [[ -e "${WORKSPACE_ROOT}/${source_dir}/${link_target}" ]] || \
      fail "RepoWiki 失效的本地链接：${source_file} -> ${link_target}"
  done < <(
    cd "${WORKSPACE_ROOT}"
    rg -No --replace '$1' '\]\(([^)#]+(?:#[^)]*)?)' artifacts/repowiki --glob '*.md'
  )
else
  echo "提示：未设置 DEEPSEEK_API_KEY，跳过 RepoWiki 产物验收。"
fi

if rg -n '\[LLM Error\]|TODO: LLM|replace-with-your-own-key' \
  "${WORKSPACE_ROOT}/learning-docs" "${WORKSPACE_ROOT}/tutorials" \
  "${WORKSPACE_ROOT}/artifacts/codewiki"; then
  fail "文档中存在生成错误或占位文本"
fi

"${WORKSPACE_ROOT}/tutorials/scripts/verify_all.sh" || \
  fail "教程源码或 Markdown 契约验收失败"

python "${WORKSPACE_ROOT}/tutorials/web/verify_site.py" || \
  fail "教程网页验收失败"

echo "验收通过：源码版本、工具版本、Wiki 与六篇教程均符合静态契约。"
