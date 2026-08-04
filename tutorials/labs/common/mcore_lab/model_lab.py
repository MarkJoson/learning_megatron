"""Real forward/backward smokes for MCore model families and extension points."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from megatron.core.models.T5.t5_model import T5Model
from megatron.core.models.T5.t5_spec import (
    get_t5_decoder_with_local_block_spec,
    get_t5_encoder_with_local_block_spec,
)
from megatron.core.models.bert.bert_layer_specs import bert_layer_local_spec
from megatron.core.models.bert.bert_model import BertModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.mamba.mamba_layer_specs import mamba_stack_spec
from megatron.core.models.mamba.mamba_model import MambaModel
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer

from .evidence import write_evidence
from .runtime import Topology, initialize, shutdown


class InstrumentedTransformerLayer(TransformerLayer):
    """A contribution-style layer that records real forward invocations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("tutorial_forward_calls", torch.zeros((), dtype=torch.int64), persistent=False)

    def forward(self, *args, **kwargs):
        self.tutorial_forward_calls.add_(1)
        return super().forward(*args, **kwargs)


def instrumented_local_spec() -> ModuleSpec:
    base = get_gpt_layer_local_spec()
    return ModuleSpec(
        module=InstrumentedTransformerLayer,
        params=base.params,
        submodules=base.submodules,
    )


def base_config(*, hidden_size: int = 128, layers: int = 2, fp8: str | None = None):
    return TransformerConfig(
        num_layers=layers,
        hidden_size=hidden_size,
        num_attention_heads=4,
        ffn_hidden_size=hidden_size * 4,
        kv_channels=hidden_size // 4,
        use_cpu_initialization=False,
        params_dtype=torch.bfloat16 if fp8 else torch.float32,
        pipeline_dtype=torch.bfloat16 if fp8 else torch.float32,
        bf16=bool(fp8),
        fp8=fp8,
    )


def dummy_inputs(vocab_size: int, sequence_length: int = 16, batch_size: int = 2):
    tokens = torch.arange(sequence_length, device="cuda").repeat(batch_size, 1) % vocab_size
    positions = torch.arange(sequence_length, device="cuda").repeat(batch_size, 1)
    causal_mask = torch.triu(
        torch.ones((1, 1, sequence_length, sequence_length), device="cuda", dtype=torch.bool),
        diagonal=1,
    )
    return tokens, positions, causal_mask


def backward_metrics(model: MegatronModule, output: torch.Tensor) -> dict[str, float]:
    loss = output.float().square().mean()
    loss.backward()
    grad_tensors = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    nonzero = sum(int(torch.count_nonzero(gradient)) for gradient in grad_tensors)
    if not torch.isfinite(loss) or nonzero == 0:
        raise AssertionError("model smoke produced a non-finite loss or zero gradients")
    return {"loss": float(loss), "gradient_tensors": len(grad_tensors), "nonzero_gradients": nonzero}


def smoke_gpt(kind: str) -> dict[str, object]:
    fp8 = "hybrid" if kind == "fp8" else None
    config = base_config(fp8=fp8)
    spec = (
        get_gpt_layer_with_transformer_engine_spec(fp8=fp8)
        if fp8
        else instrumented_local_spec()
    )
    model = GPTModel(config, spec, vocab_size=512, max_sequence_length=16, position_embedding_type="rope").cuda()
    if fp8:
        model = model.bfloat16()
    tokens, positions, mask = dummy_inputs(512)
    output = model(tokens, positions, mask)
    metrics: dict[str, object] = backward_metrics(model, output)
    if kind == "plugin":
        calls = [int(layer.tutorial_forward_calls) for layer in model.decoder.layers]
        if calls != [1] * config.num_layers:
            raise AssertionError(f"instrumented ModuleSpec was not used: {calls}")
        metrics["layer_forward_calls"] = calls
    else:
        te_modules = [type(module).__name__ for module in model.modules() if type(module).__name__.startswith("TE")]
        if not te_modules or config.fp8 != "hybrid":
            raise AssertionError("FP8 Transformer Engine modules were not active")
        metrics["transformer_engine_modules"] = sorted(set(te_modules))
        metrics["fp8_recipe"] = config.fp8
    return metrics


def smoke_bert() -> dict[str, object]:
    config = base_config()
    model = BertModel(config, 0, bert_layer_local_spec, vocab_size=512, max_sequence_length=16).cuda()
    tokens, _, _ = dummy_inputs(512)
    attention_mask = torch.ones(tokens.shape, dtype=torch.bool, device="cuda")
    output = model(tokens, attention_mask)[0]
    return backward_metrics(model, output)


def smoke_t5() -> dict[str, object]:
    config = base_config()
    model = T5Model(
        encoder_config=config,
        config=config,
        transformer_encoder_layer_spec=get_t5_encoder_with_local_block_spec(config.num_layers),
        transformer_decoder_layer_spec=get_t5_decoder_with_local_block_spec(config.num_layers),
        vocab_size=512,
        max_sequence_length=16,
    ).cuda()
    tokens, _, _ = dummy_inputs(512)
    mask = torch.ones((1, 16, 16), dtype=torch.bool, device="cuda")
    output = model(tokens, tokens, mask, mask, mask)
    return backward_metrics(model, output)


def smoke_mamba() -> dict[str, object]:
    config = base_config(hidden_size=256, layers=3)
    model = MambaModel(
        config,
        mamba_stack_spec,
        vocab_size=512,
        max_sequence_length=16,
        hybrid_attention_ratio=0.3,
        hybrid_mlp_ratio=0.3,
    ).cuda()
    tokens, positions, mask = dummy_inputs(512)
    output = model(tokens, positions, mask)
    metrics = backward_metrics(model, output)
    metrics["layer_types"] = [type(layer).__name__ for layer in model.decoder.layers]
    return metrics


SMOKES = {
    "plugin": lambda: smoke_gpt("plugin"),
    "fp8": lambda: smoke_gpt("fp8"),
    "bert": smoke_bert,
    "t5": smoke_t5,
    "mamba": smoke_mamba,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=sorted(SMOKES))
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    started_at = time.time()
    initialize(Topology(), seed=1234)
    try:
        metrics = SMOKES[args.kind]()
        if torch.distributed.get_rank() == 0:
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
            if args.evidence:
                write_evidence(
                    args.evidence,
                    tutorial="04-model-plugins",
                    command=sys.argv,
                    started_at=started_at,
                    metrics={"kind": args.kind, **metrics},
                )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
