#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PORT="${1:-8000}"

python "${WORKSPACE_ROOT}/tutorials/web/build.py"

cd "${WORKSPACE_ROOT}/artifacts"
echo "Tutorials: http://127.0.0.1:${PORT}/tutorials-web/"
echo "CodeWiki: http://127.0.0.1:${PORT}/codewiki/"
echo "RepoWiki: http://127.0.0.1:${PORT}/repowiki/html/repowiki.html"
exec "${WORKSPACE_ROOT}/.venvs/codewiki/bin/python" -m http.server \
  --bind 127.0.0.1 "${PORT}"
