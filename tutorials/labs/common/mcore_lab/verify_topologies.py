"""Validate that every required 8-GPU topology ran and began from the same loss."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED = (
    "dp8_distopt",
    "tp2_sp",
    "tp2_pp2",
    "tp2_pp2_vpp2",
    "tp2_cp2",
    "fsdp8",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--atol", type=float, default=0.2)
    args = parser.parse_args()
    reports = {
        name: json.loads((args.evidence_dir / f"{name}.json").read_text()) for name in REQUIRED
    }
    for name, report in reports.items():
        if report["status"] != "pass" or report["metrics"]["steps"] < 1:
            raise AssertionError(f"{name} did not complete a training step")
        if report["metrics"]["topology"]["world_size"] != 8:
            raise AssertionError(f"{name} was not an 8-rank run")
    reference = reports["dp8_distopt"]["metrics"]["initial_loss_median"]
    differences = {
        name: abs(report["metrics"]["initial_loss_median"] - reference)
        for name, report in reports.items()
    }
    failures = {name: value for name, value in differences.items() if value > args.atol}
    if failures:
        raise AssertionError(f"topology loss mismatch: {failures}")
    print(json.dumps({"status": "pass", "loss_atol": args.atol, "differences": differences}, indent=2))


if __name__ == "__main__":
    main()
