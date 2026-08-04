"""A small, pure-MCore GPT trainer used by tutorials 2 and 3."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.torch_fully_sharded_data_parallel import (
    TorchFullyShardedDataParallel,
)
from megatron.core.enums import ModelType
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.transformer.transformer_config import TransformerConfig

from .evidence import write_evidence
from .runtime import Topology, describe, initialize, shutdown
from .tokenizer import SentencePieceMegatronTokenizer


class RepeatingBatchIterator(Iterator[dict[str, torch.Tensor]]):
    def __init__(self, batch: dict[str, torch.Tensor]):
        self.batch = batch

    def __iter__(self) -> "RepeatingBatchIterator":
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        return self.batch


def make_batch(prefix: Path, batch_size: int, sequence_length: int) -> dict[str, torch.Tensor]:
    dataset = IndexedDataset(str(prefix), mmap=True)
    token_rows: list[np.ndarray] = []
    row_index = 0
    while len(token_rows) < batch_size:
        row = dataset[row_index % len(dataset)].astype(np.int64)
        row_index += 1
        if row.size < 2:
            continue
        repeats = math.ceil((sequence_length + 1) / row.size)
        token_rows.append(np.tile(row, repeats)[: sequence_length + 1])
    matrix = torch.from_numpy(np.stack(token_rows))
    tokens = matrix[:, :-1].contiguous()
    labels = matrix[:, 1:].contiguous()
    position_ids = torch.arange(sequence_length, dtype=torch.long).unsqueeze(0).expand_as(tokens)
    attention_mask = torch.triu(
        torch.ones((1, 1, sequence_length, sequence_length), dtype=torch.bool), diagonal=1
    )
    return {
        "tokens": tokens,
        "labels": labels,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "loss_mask": torch.ones_like(tokens, dtype=torch.float32),
    }


def build_model(args: argparse.Namespace, vocab_size: int):
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    config = TransformerConfig(
        num_layers=args.layers,
        hidden_size=args.hidden_size,
        num_attention_heads=args.attention_heads,
        ffn_hidden_size=args.hidden_size * 4,
        use_cpu_initialization=False,
        params_dtype=dtype,
        pipeline_dtype=dtype,
        sequence_parallel=args.sequence_parallel,
        tensor_model_parallel_size=args.tp,
        pipeline_model_parallel_size=args.pp,
        context_parallel_size=args.cp,
        expert_model_parallel_size=args.ep,
        expert_tensor_parallel_size=args.expert_tp or args.tp,
        num_moe_experts=args.num_experts,
        moe_router_topk=args.moe_topk,
        moe_grouped_gemm=args.grouped_gemm,
        add_bias_linear=not args.disable_bias_linear,
        moe_token_dispatcher_type="alltoall" if args.num_experts else "allgather",
        moe_aux_loss_coeff=1e-2 if args.num_experts else 0.0,
        fp8=args.fp8,
        enable_cuda_graph=args.cuda_graph,
        use_te_rng_tracker=args.cuda_graph,
        recompute_granularity="full" if args.recompute else None,
        recompute_method="uniform" if args.recompute else None,
        recompute_num_layers=1 if args.recompute else None,
    )
    config.finalize_model_grads_func = finalize_model_grads
    layer_spec = (
        get_gpt_layer_with_transformer_engine_spec(
            num_experts=args.num_experts,
            moe_grouped_gemm=args.grouped_gemm,
            fp8=args.fp8,
        )
        if args.transformer_engine
        else get_gpt_layer_local_spec()
    )
    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=args.overlap_grad_reduce,
        use_distributed_optimizer=args.distributed_optimizer,
    )
    def build_chunk(pre_process: bool, post_process: bool, disable_bucketing: bool = False):
        chunk = GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            vocab_size=vocab_size,
            max_sequence_length=args.sequence_length,
            pre_process=pre_process,
            post_process=post_process,
            position_embedding_type="rope",
            rotary_percent=1.0,
            # FSDP2 replaces Parameters with DTensors; v0.10 explicitly
            # requires untied input/output embeddings for this path.
            share_embeddings_and_output_weights=not args.fsdp,
        ).cuda()
        chunk.model_type = ModelType.encoder_or_decoder
        if args.bf16:
            chunk = chunk.bfloat16()
        if args.fsdp:
            if args.distributed_optimizer:
                raise ValueError("FSDP and MCore distributed optimizer are separate experiments")
            return TorchFullyShardedDataParallel(config, chunk)
        return DistributedDataParallel(config, ddp_config, chunk, disable_bucketing)

    if args.virtual_pp is not None:
        if args.pp <= 1:
            raise ValueError("virtual pipeline parallelism requires PP > 1")
        chunks = []
        for virtual_rank in range(args.virtual_pp):
            parallel_state.set_virtual_pipeline_model_parallel_rank(virtual_rank)
            chunks.append(
                build_chunk(
                    parallel_state.is_pipeline_first_stage(),
                    parallel_state.is_pipeline_last_stage(),
                    disable_bucketing=virtual_rank > 0,
                )
            )
        parallel_state.set_virtual_pipeline_model_parallel_rank(0)
        return chunks, config

    return (
        build_chunk(
            parallel_state.is_pipeline_first_stage(),
            parallel_state.is_pipeline_last_stage(),
        ),
        config,
    )


def slice_batch_for_context_parallel(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cp_size = parallel_state.get_context_parallel_world_size()
    if cp_size == 1:
        return batch
    cp_rank = parallel_state.get_context_parallel_rank()
    result = {}
    for key, value in batch.items():
        sequence_dim = 2 if key == "attention_mask" else 1
        if value.shape[sequence_dim] % (2 * cp_size) != 0:
            raise ValueError(f"{key} sequence dimension must be divisible by 2*CP")
        reshaped = value.view(
            *value.shape[:sequence_dim],
            2 * cp_size,
            value.shape[sequence_dim] // (2 * cp_size),
            *value.shape[sequence_dim + 1 :],
        )
        indices = torch.tensor(
            [cp_rank, 2 * cp_size - cp_rank - 1], device=value.device, dtype=torch.long
        )
        selected = reshaped.index_select(sequence_dim, indices)
        result[key] = selected.view(
            *selected.shape[:sequence_dim], -1, *selected.shape[sequence_dim + 2 :]
        )
    return result


def forward_step(data_iterator, model):
    batch = next(data_iterator)
    device = torch.cuda.current_device()
    tokens = batch["tokens"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    position_ids = batch["position_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    loss_mask = batch["loss_mask"].to(device, non_blocking=True)
    batch_on_device = slice_batch_for_context_parallel(
        {
            "tokens": tokens,
            "labels": labels,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
        }
    )
    tokens = batch_on_device["tokens"]
    labels = batch_on_device["labels"]
    position_ids = batch_on_device["position_ids"]
    attention_mask = batch_on_device["attention_mask"]
    loss_mask = batch_on_device["loss_mask"]
    output = model(tokens, position_ids, attention_mask, labels=labels)

    def loss_func(output_tensor):
        loss = torch.sum(output_tensor.float().view(-1) * loss_mask.view(-1)) / loss_mask.sum()
        # schedules.forward_step scales the scalar loss in place by the global
        # microbatch count before backward. clone() keeps the reporting value
        # independent from that training-only scaling.
        return loss, {"lm loss": loss.detach().clone()}

    return output, loss_func


def train(args: argparse.Namespace) -> dict[str, object]:
    started_at = time.time()
    topology = Topology(args.tp, args.pp, args.cp, args.ep, args.virtual_pp, args.expert_tp)
    initialize(topology, args.seed, use_te_rng_tracker=args.cuda_graph)
    rank = torch.distributed.get_rank()
    try:
        cuda_graph_api = None
        if args.cuda_graph:
            from .compat import install_te_cuda_graph_kwargs_compat

            cuda_graph_api = install_te_cuda_graph_kwargs_compat()
        tokenizer = SentencePieceMegatronTokenizer(args.tokenizer)
        model, _ = build_model(args, tokenizer.vocab_size)
        model_chunks = model if isinstance(model, list) else [model]
        router_observations: list[dict[str, int]] = []
        router_hooks = []
        if args.num_experts:
            def observe_router(_module, inputs, output):
                token_count = int(inputs[0].numel() // inputs[0].shape[-1])
                assignments = int(output[1].sum().detach())
                expected = token_count * args.moe_topk
                if assignments != expected:
                    raise AssertionError(
                        f"MoE router emitted {assignments} assignments for "
                        f"{token_count} tokens at top-k={args.moe_topk}"
                    )
                router_observations.append(
                    {"tokens": token_count, "assignments": assignments, "expected": expected}
                )

            for model_chunk in model_chunks:
                for module in model_chunk.modules():
                    if type(module).__name__ == "TopKRouter":
                        router_hooks.append(module.register_forward_hook(observe_router))
            if not router_hooks:
                raise AssertionError("num_experts was set but no TopKRouter module was built")
        if args.fsdp:
            # TE FusedAdam / MegatronOptimizer create dense optimizer state and
            # copy FP32 main parameters back into model Parameters. FSDP2 has
            # already replaced those Parameters with DTensors, so use the
            # DTensor-aware PyTorch optimizer path for this experiment.
            optimizer = torch.optim.AdamW(
                (parameter for chunk in model_chunks for parameter in chunk.parameters()),
                lr=args.lr,
                weight_decay=0.01,
                foreach=False,
            )
        else:
            optimizer_config = OptimizerConfig(
                optimizer="adam",
                lr=args.lr,
                min_lr=args.lr * 0.1,
                weight_decay=0.01,
                bf16=args.bf16,
                params_dtype=torch.bfloat16 if args.bf16 else torch.float32,
                use_distributed_optimizer=args.distributed_optimizer,
                clip_grad=1.0,
            )
            optimizer = get_megatron_optimizer(optimizer_config, model_chunks)
        scheduler = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=args.lr,
            min_lr=args.lr * 0.1,
            lr_warmup_steps=0 if args.steps == 1 else max(1, args.steps // 20),
            lr_decay_steps=args.steps,
            lr_decay_style="cosine",
            start_wd=0.01,
            end_wd=0.01,
            wd_incr_steps=args.steps,
            wd_incr_style="constant",
        )
        batch = make_batch(args.data_prefix, args.micro_batch_size, args.sequence_length)
        iterator = (
            [RepeatingBatchIterator(batch) for _ in model_chunks]
            if isinstance(model, list)
            else RepeatingBatchIterator(batch)
        )
        schedule = get_forward_backward_func()
        losses: list[float] = []
        grad_norms: list[float] = []
        for model_chunk in model_chunks:
            model_chunk.train()
        torch.cuda.synchronize()
        train_started = time.time()
        for step in range(args.steps):
            optimizer.zero_grad()
            for model_chunk in model_chunks:
                model_chunk.zero_grad_buffer()
            reduced = schedule(
                forward_step_func=forward_step,
                data_iterator=iterator,
                model=model,
                num_microbatches=args.num_microbatches,
                seq_length=args.sequence_length,
                micro_batch_size=args.micro_batch_size,
                decoder_seq_length=args.sequence_length,
                forward_only=False,
            )
            if args.fsdp:
                optimizer.step()
                update_successful, grad_norm = True, None
            else:
                update_successful, grad_norm, _ = optimizer.step()
            if not update_successful:
                raise RuntimeError(f"optimizer skipped step {step}")
            scheduler.step(
                args.num_microbatches
                * args.micro_batch_size
                * parallel_state.get_data_parallel_world_size(with_context_parallel=False)
            )
            loss_sum = torch.tensor(0.0, device="cuda")
            loss_count = torch.tensor(0.0, device="cuda")
            if reduced:
                loss_sum.fill_(float(reduced[0]["lm loss"]))
                loss_count.fill_(1.0)
            torch.distributed.all_reduce(loss_sum)
            torch.distributed.all_reduce(loss_count)
            if loss_count.item() > 0:
                loss = (loss_sum / loss_count).item()
                losses.append(loss)
                if rank == 0 and (step == 0 or (step + 1) % args.log_interval == 0):
                    print(json.dumps({"step": step + 1, "loss": loss}, ensure_ascii=False))
            if grad_norm is not None:
                grad_norms.append(float(grad_norm))
        torch.cuda.synchronize()
        train_seconds = time.time() - train_started
        if not losses or not all(math.isfinite(value) for value in losses + grad_norms):
            raise AssertionError("loss or gradient norm is not finite")
        window = min(10, max(1, len(losses) // 4))
        initial = float(np.median(losses[:window]))
        final = float(np.median(losses[-window:]))
        ratio = final / initial
        if args.assert_loss_drop and ratio > 0.70:
            raise AssertionError(f"loss ratio {ratio:.4f} is above 0.70")
        expert_gradient_elements = 0
        if args.num_experts:
            for model_chunk in model_chunks:
                for name, parameter in model_chunk.named_parameters():
                    if ".experts." not in name:
                        continue
                    gradient = getattr(parameter, "main_grad", None)
                    if gradient is None:
                        gradient = parameter.grad
                    if gradient is not None:
                        expert_gradient_elements += int(torch.count_nonzero(gradient))
            expert_gradient_tensor = torch.tensor(expert_gradient_elements, device="cuda")
            torch.distributed.all_reduce(expert_gradient_tensor)
            expert_gradient_elements = int(expert_gradient_tensor)
            if not router_observations or expert_gradient_elements == 0:
                raise AssertionError("MoE did not record routing or nonzero expert gradients")
        cuda_graph_runners = 0
        if args.cuda_graph:
            for model_chunk in model_chunks:
                for module in model_chunk.modules():
                    runners = getattr(module, "cudagraph_runners", None)
                    if runners is not None:
                        cuda_graph_runners += len(runners)
            if cuda_graph_runners == 0:
                raise AssertionError("CUDA graph was enabled but no graph runner was captured")
        metrics = {
            "topology": describe(),
            "steps": args.steps,
            "initial_loss_median": initial,
            "final_loss_median": final,
            "loss_ratio": ratio,
            "train_seconds": train_seconds,
            "tokens_per_second_per_rank": (
                args.steps
                * args.num_microbatches
                * args.micro_batch_size
                * args.sequence_length
                / train_seconds
            ),
            "features": {
                "bf16": args.bf16,
                "transformer_engine": args.transformer_engine,
                "sequence_parallel": args.sequence_parallel,
                "distributed_optimizer": args.distributed_optimizer,
                "activation_recompute": args.recompute,
                "mcore_fsdp": args.fsdp,
                "fp8": args.fp8,
                "cuda_graph": args.cuda_graph,
                "cuda_graph_api": cuda_graph_api,
                "cuda_graph_runners": cuda_graph_runners,
                "num_experts": args.num_experts,
                "bias_linear": not args.disable_bias_linear,
                "optimizer": "torch-adamw" if args.fsdp else "megatron-adam",
            },
        }
        if args.num_experts:
            metrics["moe"] = {
                "router_forward_calls_local": len(router_observations),
                "first_router_observation": router_observations[0],
                "nonzero_expert_gradient_elements_all_ranks": expert_gradient_elements,
            }
        if rank == 0 and args.evidence:
            write_evidence(
                args.evidence,
                tutorial=args.tutorial_name
                or (
                    "02-single-gpu-trainer"
                    if args.tp == args.pp == args.cp == 1
                    else "03-eight-gpu-parallelism"
                ),
                command=sys.argv,
                started_at=started_at,
                metrics=metrics,
            )
        if rank == 0:
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
        for hook in router_hooks:
            hook.remove()
        return metrics
    finally:
        shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-prefix", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--num-microbatches", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--expert-tp", type=int)
    parser.add_argument("--virtual-pp", type=int)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--distributed-optimizer", action="store_true")
    parser.add_argument("--overlap-grad-reduce", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--transformer-engine", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--fsdp", action="store_true")
    parser.add_argument("--num-experts", type=int)
    parser.add_argument("--moe-topk", type=int, default=2)
    parser.add_argument("--grouped-gemm", action="store_true")
    parser.add_argument("--disable-bias-linear", action="store_true")
    parser.add_argument("--fp8", choices=("e4m3", "hybrid"))
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--assert-loss-drop", action="store_true")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--tutorial-name")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
