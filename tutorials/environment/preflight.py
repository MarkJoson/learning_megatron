#!/usr/bin/env python3
"""Fail-fast hardware and dependency probe for the tutorial containers."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
from pathlib import Path


def module_version(name: str) -> str:
    module = importlib.import_module(name)
    return str(getattr(module, "__version__", "installed"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack", choices=("train", "export"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; GPU fallbacks are forbidden in these tutorials")

    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        torch.distributed.init_process_group("nccl")
        probe = torch.tensor(float(rank + 1), device="cuda")
        torch.distributed.all_reduce(probe)
        expected = world_size * (world_size + 1) / 2
        if probe.item() != expected:
            raise AssertionError((probe.item(), expected))

    capability = torch.cuda.get_device_capability(local_rank)
    if capability < (8, 9):
        raise SystemExit(f"FP8 tutorial requires compute capability >= 8.9, got {capability}")

    modules = {"torch": torch.__version__, "megatron.core": module_version("megatron.core")}
    if args.stack == "train":
        for name in ("transformer_engine", "apex", "mamba_ssm", "causal_conv1d"):
            modules[name] = module_version(name)
    else:
        modules["tensorrt_llm"] = module_version("tensorrt_llm")

    report = {
        "schema_version": 1,
        "stack": args.stack,
        "python": platform.python_version(),
        "rank": rank,
        "world_size": world_size,
        "gpu": torch.cuda.get_device_name(local_rank),
        "compute_capability": list(capability),
        "modules": modules,
        "status": "pass",
    }
    if rank == 0:
        payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
        print(payload)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
