"""Write a final marker only after every preceding shell-script check succeeded."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .evidence import write_evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tutorial", required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--check", action="append", default=[])
    parser.add_argument("--require", type=Path, action="append", default=[])
    args = parser.parse_args()
    missing = [str(path) for path in args.require if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required component evidence is missing: {missing}")
    started_at = time.time()
    write_evidence(
        args.evidence,
        tutorial=args.tutorial,
        command=sys.argv,
        started_at=started_at,
        metrics={
            "checks": args.check,
            "required_component_evidence": [str(path) for path in args.require],
        },
    )


if __name__ == "__main__":
    main()
