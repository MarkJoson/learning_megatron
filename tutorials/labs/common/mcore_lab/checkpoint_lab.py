"""Cross-topology distributed checkpoint, async queue, and corruption exercise."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.distributed.checkpoint.api import CheckpointException

from megatron.core import dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.core import maybe_load_config
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.dist_checkpointing.strategies.async_utils import AsyncCallsQueue

from .evidence import write_evidence
from .runtime import Topology, initialize, shutdown


def initial_state() -> tuple[dict[str, object], torch.Tensor, torch.Tensor]:
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    pp_rank = parallel_state.get_pipeline_model_parallel_rank()
    pp_size = parallel_state.get_pipeline_model_parallel_world_size()
    dp_rank = parallel_state.get_data_parallel_rank(with_context_parallel=False)
    model_local = torch.tensor([[10.0 * tp_rank + pp_rank]], device="cuda")
    model_global = torch.tensor([[0.0, 1.0], [10.0, 11.0]], device="cuda")
    model_parallel_rank = pp_rank * tp_size + tp_rank
    optimizer_local = torch.arange(4, device="cuda", dtype=torch.float32) + 4 * model_parallel_rank
    optimizer_global = torch.arange(tp_size * pp_size * 4, device="cuda", dtype=torch.float32)
    state = {
        "model": ShardedTensor.from_rank_offsets(
            "model.weight",
            model_local,
            (0, tp_rank, tp_size),
            (1, pp_rank, pp_size),
            replica_id=dp_rank,
        ),
        "optimizer": ShardedTensor.from_rank_offsets(
            "optimizer.exp_avg",
            optimizer_local,
            (0, model_parallel_rank, tp_size * pp_size),
            replica_id=dp_rank,
        ),
        "training_state": {
            "iteration": 17,
            "consumed_samples": 544,
            "scheduler": {"num_steps": 17},
            "rng_seed": 20260803,
        },
    }
    return state, model_global, optimizer_global


def load_full(checkpoint_dir: Path, model_shape: torch.Size, optimizer_shape: torch.Size):
    rank = torch.distributed.get_rank()
    request = {
        "model": ShardedTensor.from_rank_offsets(
            "model.weight", torch.empty(model_shape, device="cuda"), replica_id=rank
        ),
        "optimizer": ShardedTensor.from_rank_offsets(
            "optimizer.exp_avg", torch.empty(optimizer_shape, device="cuda"), replica_id=rank
        ),
        "training_state": {
            "iteration": 0,
            "consumed_samples": 0,
            "scheduler": {"num_steps": 0},
            "rng_seed": 0,
        },
    }
    return dist_checkpointing.load(request, str(checkpoint_dir))


def make_corrupt_copy(checkpoint_dir: Path, corrupt_dir: Path) -> str:
    if corrupt_dir.exists():
        raise FileExistsError(corrupt_dir)
    shutil.copytree(checkpoint_dir, corrupt_dir)
    candidates = [
        path
        for path in corrupt_dir.rglob("*")
        if path.is_file() and path.suffix == ".distcp"
    ]
    if not candidates:
        raise RuntimeError("checkpoint has no tensor shard files to corrupt")
    victim = max(candidates, key=lambda path: path.stat().st_size)
    victim.unlink()
    return str(victim.relative_to(corrupt_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    started_at = time.time()
    checkpoint_dir = args.run_dir / "checkpoint"
    corrupt_dir = args.run_dir / "checkpoint-corrupt"

    if os.environ.get("RANK") == "0":
        print(json.dumps({"checkpoint_stage": "initialize-start"}), flush=True)
    initialize(Topology(tensor=2, pipeline=2), seed=1234)
    try:
        rank = torch.distributed.get_rank()
        if rank == 0:
            print(json.dumps({"checkpoint_stage": "initialize-complete"}), flush=True)
        creation_error = [None]
        if rank == 0:
            try:
                args.run_dir.mkdir(parents=True, exist_ok=False)
                # MCore's save entry point intentionally requires an existing,
                # empty destination directory on rank 0.
                checkpoint_dir.mkdir()
            except FileExistsError:
                creation_error[0] = f"use a new --run-dir: {args.run_dir}"
        torch.distributed.broadcast_object_list(creation_error, src=0)
        if creation_error[0] is not None:
            raise FileExistsError(creation_error[0])
        torch.distributed.barrier()
        if rank == 0:
            print(json.dumps({"checkpoint_stage": "run-directory-ready"}), flush=True)

        state, model_global, optimizer_global = initial_state()
        if rank == 0:
            print(json.dumps({"checkpoint_stage": "async-save-start"}), flush=True)
        request = dist_checkpointing.save(
            state,
            str(checkpoint_dir),
            async_sharded_save=True,
        )
        if request is None:
            raise RuntimeError("selected checkpoint backend did not provide an async request")
        if rank == 0:
            print(json.dumps({"checkpoint_stage": "async-request-created"}), flush=True)
        queue = AsyncCallsQueue()
        queue.schedule_async_request(request)
        finalized = queue.maybe_finalize_async_calls(blocking=True)
        if finalized != [0]:
            raise AssertionError(f"unexpected finalized async calls: {finalized}")
        torch.distributed.barrier()
        if rank == 0:
            print(json.dumps({"checkpoint_stage": "async-save-finalized"}), flush=True)

        parallel_state.destroy_model_parallel()
        parallel_state.initialize_model_parallel(1, 1)
        loaded = load_full(checkpoint_dir, model_global.shape, optimizer_global.shape)
        if rank == 0:
            print(json.dumps({"checkpoint_stage": "cross-topology-load-complete"}), flush=True)
        if not torch.equal(loaded["model"], model_global):
            raise AssertionError("model tensor changed during TP/PP resharding")
        if not torch.equal(loaded["optimizer"], optimizer_global):
            raise AssertionError("optimizer tensor changed during TP/PP resharding")
        if loaded["training_state"] != state["training_state"]:
            raise AssertionError("common training state did not round-trip")

        victim = None
        if rank == 0:
            victim = make_corrupt_copy(checkpoint_dir, corrupt_dir)
            if maybe_load_config(str(corrupt_dir)) is None:
                raise AssertionError("corrupt checkpoint lost all recognizable metadata")
        victim_box = [victim]
        torch.distributed.broadcast_object_list(victim_box, src=0)
        torch.distributed.barrier()
        corrupt_error = None
        try:
            load_full(corrupt_dir, model_global.shape, optimizer_global.shape)
        except (Exception, CheckpointException) as error:
            # PyTorch's collective CheckpointException derives directly from
            # BaseException, so it must be named explicitly here.
            corrupt_error = type(error).__name__
        failed_as_expected = torch.tensor(int(corrupt_error is not None), device="cuda")
        torch.distributed.all_reduce(failed_as_expected, op=torch.distributed.ReduceOp.MIN)
        if failed_as_expected.item() != 1:
            raise AssertionError("strict load unexpectedly accepted a checkpoint with a missing shard")
        metrics = {
            "save_topology": {"tp": 2, "pp": 2, "dp": 2},
            "load_topology": {"tp": 1, "pp": 1, "dp": 8},
            "async_requests_finalized": finalized,
            "model_tensor": loaded["model"].cpu().tolist(),
            "optimizer_values": loaded["optimizer"].cpu().tolist(),
            "training_state": loaded["training_state"],
            "corrupt_removed_file": victim_box[0],
            "corrupt_load_error": corrupt_error,
        }
        if rank == 0:
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
            if args.evidence:
                write_evidence(
                    args.evidence,
                    tutorial="05-checkpoint-recovery",
                    command=sys.argv,
                    started_at=started_at,
                    metrics=metrics,
                )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
