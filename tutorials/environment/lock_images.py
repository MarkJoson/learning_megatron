#!/usr/bin/env python3
"""Record immutable local Docker image IDs without embedding registry credentials."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


IMAGES = {
    "train": ("learning-megatron:train-v0.10", "nvcr.io/nvidia/pytorch:24.07-py3"),
    "export": (
        "learning-megatron:export-v0.10",
        "nvcr.io/nvidia/tritonserver:25.01-trtllm-python-py3",
    ),
}


def inspect(tag: str) -> tuple[str | None, str]:
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        text=True,
        capture_output=True,
        check=False,
    )
    return (result.stdout.strip() or None, "built" if result.returncode == 0 else "not-built")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {
        "schema_version": 1,
        "source_commit": "7ee599a25ca15f042c1087176b73ebddb0566d02",
        "images": {},
    }
    for name, (tag, base) in IMAGES.items():
        image_id, status = inspect(tag)
        payload["images"][name] = {
            "tag": tag,
            "base": base,
            "image_id": image_id,
            "status": status,
        }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
