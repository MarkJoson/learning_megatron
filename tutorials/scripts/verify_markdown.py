#!/usr/bin/env python3
"""Static contract checker for timeboxed tutorials and path-tagged code edits."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = [ROOT / "tutorials" / f"0{index}-{name}.md" for index, name in (
    (1, "data-product"),
    (2, "single-gpu-trainer"),
    (3, "eight-gpu-parallelism"),
    (4, "model-plugins"),
    (5, "checkpoint-recovery"),
    (6, "inference-export"),
)]
PATH_BLOCK = re.compile(r"```\w+\s+path=([^\s]+)\s+step=([^\s]+)")
LOCAL_LINK = re.compile(r"\[[^]]+\]\((?!https?://|#)([^)#]+)")


def main() -> None:
    errors: list[str] = []
    for tutorial in TUTORIALS:
        if not tutorial.is_file():
            errors.append(f"missing tutorial: {tutorial.relative_to(ROOT)}")
            continue
        text = tutorial.read_text(encoding="utf-8")
        time_match = re.search(r"目标时间：([0-9.]+) 小时", text)
        if not time_match or not 4 < float(time_match.group(1)) < 12:
            errors.append(f"invalid 4-12 hour budget: {tutorial.name}")
        section_minutes = sum(int(value) for value in re.findall(r"（(\d+) 分钟）", text))
        if time_match and abs(section_minutes / 60 - float(time_match.group(1))) > 1e-9:
            errors.append(
                f"section estimates sum to {section_minutes / 60:g}h, not target "
                f"{time_match.group(1)}h: {tutorial.name}"
            )
        blocks = PATH_BLOCK.findall(text)
        if len(blocks) < 4:
            errors.append(f"need at least four path-tagged edits: {tutorial.name}")
        seen_steps = set()
        for target, step in blocks:
            if step in seen_steps:
                errors.append(f"duplicate step {step}: {tutorial.name}")
            seen_steps.add(step)
            if not (ROOT / target).is_file():
                errors.append(f"missing code target {target}: {tutorial.name}")
        if "最终验收" not in text or "源码航标" not in text:
            errors.append(f"missing acceptance or source navigation: {tutorial.name}")
        for target in LOCAL_LINK.findall(text):
            if not (tutorial.parent / target).resolve().exists():
                errors.append(f"broken link {target}: {tutorial.name}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"tutorial markdown contract passed: {len(TUTORIALS)} tutorials")


if __name__ == "__main__":
    main()
