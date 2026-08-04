#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
EXPECTED_COMMIT="7ee599a25ca15f042c1087176b73ebddb0566d02"

[[ "$(git -C "${WORKSPACE_ROOT}/Megatron-LM" rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]]
[[ -z "$(git -C "${WORKSPACE_ROOT}/Megatron-LM" status --short)" ]]
python -m compileall -q "${WORKSPACE_ROOT}/tutorials/labs/common"
python "${SCRIPT_DIR}/verify_markdown.py"

if [[ "${1:-}" == "--require-evidence" ]]; then
  python "${SCRIPT_DIR}/verify_evidence.py"
fi

echo "tutorial source and documentation checks passed"
