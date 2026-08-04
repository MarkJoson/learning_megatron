"""Real ModelOpt FP8 calibration on a tiny MCore GPT."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from megatron.core.inference.modelopt_support.gpt.model_specs import get_gpt_layer_modelopt_spec
from megatron.core.inference.modelopt_support.gpt.state_dict_hooks import (
    mcore_gpt_load_te_state_dict_pre_hook,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig

from .evidence import write_evidence
from .runtime import Topology, initialize, shutdown


def make_model(spec):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=2,
        ffn_hidden_size=256,
        use_cpu_initialization=False,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
    )
    return GPTModel(config, spec, vocab_size=512, max_sequence_length=32).cuda().bfloat16().eval()


def batch():
    tokens = torch.arange(32, device="cuda").repeat(4, 1) % 512
    positions = torch.arange(32, device="cuda").repeat(4, 1)
    mask = torch.triu(torch.ones((1, 1, 32, 32), device="cuda", dtype=torch.bool), diagonal=1)
    return tokens, positions, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    started_at = time.time()
    initialize(Topology(), seed=1234)
    try:
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_tensorrt_llm_checkpoint

        reference = make_model(get_gpt_layer_with_transformer_engine_spec())
        quantized = make_model(get_gpt_layer_modelopt_spec())
        handle = quantized._register_load_state_dict_pre_hook(mcore_gpt_load_te_state_dict_pre_hook)
        quantized.load_state_dict(reference.state_dict())
        handle.remove()
        inputs = batch()
        with torch.inference_mode():
            reference_logits = reference(*inputs).float()

        def calibration_loop(model):
            with torch.inference_mode():
                for _ in range(4):
                    model(*inputs)

        config = mtq.FP8_DEFAULT_CFG
        config["quant_cfg"]["*output_layer*"] = {"enable": False}
        mtq.quantize(quantized, config, calibration_loop)
        with torch.inference_mode():
            quantized_logits = quantized(*inputs).float()
        cosine = float(F.cosine_similarity(reference_logits.flatten(), quantized_logits.flatten(), dim=0))
        top1 = float((reference_logits.argmax(-1) == quantized_logits.argmax(-1)).float().mean())
        if cosine < 0.98:
            raise AssertionError(f"ModelOpt FP8 cosine similarity is only {cosine}")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        export_tensorrt_llm_checkpoint(
            quantized,
            "gptnext",
            torch.bfloat16,
            export_dir=str(args.output_dir),
            inference_tensor_parallel=1,
            inference_pipeline_parallel=1,
            use_nfs_workspace=True,
        )
        metrics = {"quantization": "FP8", "logits_cosine": cosine, "top1_agreement": top1}
        if torch.distributed.get_rank() == 0:
            print(json.dumps(metrics, indent=2))
            if args.evidence:
                write_evidence(
                    args.evidence,
                    tutorial="06-inference-export-modelopt",
                    command=sys.argv,
                    started_at=started_at,
                    metrics=metrics,
                )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
