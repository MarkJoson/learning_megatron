#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
UV_CACHE_ROOT="${WORKSPACE_ROOT}/.cache/uv"
TIKTOKEN_CACHE_ROOT="${WORKSPACE_ROOT}/.cache/tiktoken"
REPOWIKI_ENV="${WORKSPACE_ROOT}/.venvs/repowiki"
CODEWIKI_ENV="${WORKSPACE_ROOT}/.venvs/codewiki"
CODEWIKI_COMMIT="050dd263c211fee36fd34eb45790cf0a8eab77ee"
REPOWIKI_ANALYZER="${REPOWIKI_ENV}/lib/python3.12/site-packages/repowiki/core/analyzer.py"
CODEWIKI_CODEX_PROVIDER="${CODEWIKI_ENV}/lib/python3.12/site-packages/caw/providers/codex.py"

command -v uv >/dev/null 2>&1 || {
  echo "错误：找不到 uv。请先安装 uv：https://docs.astral.sh/uv/" >&2
  exit 1
}

mkdir -p "${UV_CACHE_ROOT}" "${TIKTOKEN_CACHE_ROOT}" "${WORKSPACE_ROOT}/.venvs"

if [[ ! -x "${REPOWIKI_ENV}/bin/python" ]]; then
  uv --cache-dir "${UV_CACHE_ROOT}" venv --python 3.12 "${REPOWIKI_ENV}"
fi
uv --cache-dir "${UV_CACHE_ROOT}" pip install \
  --python "${REPOWIKI_ENV}/bin/python" \
  'repowiki[web]==0.2.0'

# RepoWiki 0.2.0 omits the output language from its global cache key. Without
# this small upstream patch, an English cache entry can silently override --lang zh.
if ! rg -q 'CACHE_SCHEMA_VERSION = "lang-v2"' "${REPOWIKI_ANALYZER}"; then
  patch --forward --batch -d "${REPOWIKI_ENV}/lib/python3.12/site-packages" -p1 \
    < "${SCRIPT_DIR}/repowiki-language-cache.patch"
fi

if [[ ! -x "${CODEWIKI_ENV}/bin/python" ]]; then
  uv --cache-dir "${UV_CACHE_ROOT}" venv --python 3.12 "${CODEWIKI_ENV}"
fi
uv --cache-dir "${UV_CACHE_ROOT}" pip install \
  --python "${CODEWIKI_ENV}/bin/python" \
  "git+https://github.com/FSoft-AI4Code/CodeWiki.git@${CODEWIKI_COMMIT}"

# The pinned CAW Codex provider passes the whole source-rich prompt as one argv
# element. Linux rejects large modules with E2BIG; stdin has no such argv limit.
if ! rg -q 'stdin=subprocess\.PIPE' "${CODEWIKI_CODEX_PROVIDER}"; then
  patch --forward --batch -d "${CODEWIKI_ENV}/lib/python3.12/site-packages" -p1 \
    < "${SCRIPT_DIR}/codewiki-codex-stdin.patch"
fi

env TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_ROOT}" \
  "${CODEWIKI_ENV}/bin/codewiki" --version
"${REPOWIKI_ENV}/bin/python" -c \
  'from importlib.metadata import version; assert version("repowiki") == "0.2.0"; print("RepoWiki", version("repowiki"))'
