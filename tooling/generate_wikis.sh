#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/generate_codewiki.sh"
"${SCRIPT_DIR}/generate_repowiki.sh"
