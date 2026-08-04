"""Minimal distributed lifecycle used by every GPU tutorial."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch

from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import initialize_rng_tracker, model_parallel_cuda_manual_seed


@dataclass(frozen=True)
class Topology:
    tensor: int = 1
    pipeline: int = 1
    context: int = 1
    expert: int = 1
    virtual_pipeline: int | None = None
    expert_tensor: int | None = None


def initialize(
    topology: Topology,
    seed: int = 1234,
    *,
    use_te_rng_tracker: bool = False,
) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; tutorial GPU paths never fall back to CPU")
    if "RANK" not in os.environ:
        raise RuntimeError("launch with torchrun, even for one GPU")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=10))
    world_size = torch.distributed.get_world_size()
    model_parallel = topology.tensor * topology.pipeline * topology.context
    if world_size % model_parallel != 0:
        raise ValueError(
            f"world_size={world_size} is not divisible by TP*PP*CP={model_parallel}"
        )
    if topology.expert > world_size:
        raise ValueError("expert parallel size cannot exceed world size")
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=topology.tensor,
        pipeline_model_parallel_size=topology.pipeline,
        virtual_pipeline_model_parallel_size=topology.virtual_pipeline,
        context_parallel_size=topology.context,
        expert_model_parallel_size=topology.expert,
        expert_tensor_parallel_size=topology.expert_tensor,
    )
    # CUDA graph replay requires TE's graph-safe Generator-backed tracker.
    # Initialize it before model_parallel_cuda_manual_seed asks for the global
    # tracker; ordinary tutorial paths retain MCore's state-tensor tracker.
    initialize_rng_tracker(use_te_rng_tracker=use_te_rng_tracker)
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    return torch.device("cuda", local_rank)


def describe() -> dict[str, int]:
    return {
        "rank": torch.distributed.get_rank(),
        "world_size": torch.distributed.get_world_size(),
        "tp_rank": parallel_state.get_tensor_model_parallel_rank(),
        "tp_size": parallel_state.get_tensor_model_parallel_world_size(),
        "pp_rank": parallel_state.get_pipeline_model_parallel_rank(),
        "pp_size": parallel_state.get_pipeline_model_parallel_world_size(),
        "cp_rank": parallel_state.get_context_parallel_rank(),
        "cp_size": parallel_state.get_context_parallel_world_size(),
        "dp_rank": parallel_state.get_data_parallel_rank(with_context_parallel=False),
        "dp_size": parallel_state.get_data_parallel_world_size(with_context_parallel=False),
        "ep_rank": parallel_state.get_expert_model_parallel_rank(),
        "ep_size": parallel_state.get_expert_model_parallel_world_size(),
    }


def shutdown() -> None:
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    parallel_state.destroy_model_parallel()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
