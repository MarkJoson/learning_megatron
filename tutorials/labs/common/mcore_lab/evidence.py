"""Create small, sanitized run manifests for tutorial acceptance runs."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from . import MCORE_COMMIT


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_commit(workspace: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(workspace / "Megatron-LM"), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        commit = result.stdout.strip()
    else:
        lock = json.loads((workspace / "tutorials/source.lock.json").read_text())
        commit = lock["commit"]
    if commit != MCORE_COMMIT:
        raise RuntimeError(f"unexpected Megatron commit: {commit}")
    return commit


def write_evidence(
    output: Path,
    *,
    tutorial: str,
    command: list[str],
    started_at: float,
    metrics: dict[str, Any],
    artifacts: list[Path] | None = None,
) -> None:
    workspace = Path(__file__).resolve().parents[4]
    gpu: dict[str, Any] | None = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = {
                "name": torch.cuda.get_device_name(),
                "capability": list(torch.cuda.get_device_capability()),
                "torch": torch.__version__,
            }
    except ImportError:
        pass

    payload = {
        "schema_version": 1,
        "tutorial": tutorial,
        "status": "pass",
        "source_commit": source_commit(workspace),
        "python": platform.python_version(),
        "gpu": gpu,
        "command": command,
        "elapsed_seconds": round(time.time() - started_at, 3),
        "metrics": metrics,
        "artifacts": {
            str(path): sha256_file(path) for path in artifacts or [] if path.is_file()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
