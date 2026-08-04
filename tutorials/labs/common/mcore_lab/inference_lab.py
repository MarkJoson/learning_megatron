"""MCore inference engine, KV-cache equivalence, and dynamic batching acceptance."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from megatron.core.inference.common_inference_params import CommonInferenceParams
from megatron.core.inference.engines.mcore_engine import MCoreEngine
from megatron.core.inference.inference_request import Status
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.inference_wrapper_config import (
    InferenceWrapperConfig,
)
from megatron.core.inference.text_generation_controllers.simple_text_generation_controller import (
    SimpleTextGenerationController,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig

from .evidence import write_evidence
from .runtime import Topology, initialize, shutdown
from .service import create_app
from .tokenizer import SentencePieceMegatronTokenizer


class GenerationTokenizer:
    def __init__(self, base: SentencePieceMegatronTokenizer):
        self.base = base
        self.vocab_size = base.vocab_size
        self.eod = base.eod
        self.bos = base.bos
        self.pad = base.pad

    def tokenize(self, text: str) -> list[int]:
        return self.base.tokenize(text).tolist()

    def detokenize(self, ids) -> str:
        return self.base.detokenize([int(token_id) for token_id in ids])


def build_engine(tokenizer: GenerationTokenizer, max_batch_size: int = 4):
    hidden_size = 128
    config = TransformerConfig(
        num_layers=2,
        hidden_size=hidden_size,
        num_attention_heads=4,
        ffn_hidden_size=512,
        use_cpu_initialization=False,
        pipeline_dtype=torch.float32,
    )
    model = GPTModel(
        config,
        get_gpt_layer_local_spec(),
        vocab_size=tokenizer.vocab_size,
        max_sequence_length=128,
        parallel_output=True,
        position_embedding_type="rope",
    ).cuda().eval()
    wrapper_config = InferenceWrapperConfig(
        hidden_size=hidden_size,
        inference_batch_times_seqlen_threshold=256,
        fp32_residual_connection=False,
        params_dtype=torch.float32,
        padded_vocab_size=tokenizer.vocab_size,
    )
    wrapper = GPTInferenceWrapper(model, wrapper_config)
    controller = SimpleTextGenerationController(wrapper, tokenizer)
    return model, wrapper, MCoreEngine(controller, max_batch_size=max_batch_size)


@torch.inference_mode()
def verify_kv_cache(wrapper: GPTInferenceWrapper, tokens: torch.Tensor) -> float:
    wrapper.prep_model_for_inference(prompts_tokens=tokens)
    full_input = wrapper.get_batch_for_context_window(0, tokens.shape[1])
    full_logits = wrapper.run_one_forward_step(full_input)

    wrapper.prep_model_for_inference(prompts_tokens=tokens)
    prefix = wrapper.get_batch_for_context_window(0, tokens.shape[1] - 1)
    wrapper.run_one_forward_step(prefix)
    final_token = wrapper.get_batch_for_context_window(tokens.shape[1] - 1, tokens.shape[1])
    cached_logits = wrapper.run_one_forward_step(final_token)
    difference = torch.max(torch.abs(full_logits[:, -1].float() - cached_logits[:, -1].float()))
    if not torch.allclose(full_logits[:, -1], cached_logits[:, -1], atol=1e-4, rtol=1e-4):
        raise AssertionError(f"KV cache changed last-token logits by {float(difference)}")
    return float(difference)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    started_at = time.time()
    initialize(Topology(), seed=1234)
    try:
        tokenizer = GenerationTokenizer(SentencePieceMegatronTokenizer(args.tokenizer))
        _, wrapper, engine = build_engine(tokenizer, max_batch_size=4)
        prompt = "张量并行和流水线并行"
        prompt_ids = tokenizer.tokenize(prompt)[:16]
        tokens = torch.tensor([prompt_ids], dtype=torch.int32, device="cuda")
        kv_max_abs_diff = verify_kv_cache(wrapper, tokens)

        prompts = [f"第{index}个请求：解释模型并行" for index in range(16)]
        params = CommonInferenceParams(num_tokens_to_generate=8, top_k=1, top_p=0.0, temperature=1.0)
        # Freeze v0.10's live completed-pool view at this call boundary.
        batched = list(engine.generate(prompts, common_inference_params=params))
        if any(request.status != Status.COMPLETED for request in batched):
            raise AssertionError("dynamic batch contains an incomplete request")
        batched_text = [request.generated_text for request in batched]
        sequential_engine = MCoreEngine(engine.text_generation_controller, max_batch_size=1)
        sequential_text = [
            list(
                sequential_engine.generate([prompt_text], common_inference_params=params)
            )[-1].generated_text
            for prompt_text in prompts
        ]
        if batched_text != sequential_text:
            raise AssertionError("dynamic batching changed greedy generation results")
        response = create_app(engine).test_client().post(
            "/v1/generate",
            json={"prompts": prompts[:4], "max_new_tokens": 4, "top_k": 1},
        )
        if response.status_code != 200 or len(response.get_json()["results"]) != 4:
            raise AssertionError(f"HTTP generation failed: {response.status_code}")
        metrics = {
            "kv_cache_max_abs_diff": kv_max_abs_diff,
            "requests": len(prompts),
            "max_batch_size": 4,
            "generated_lengths": [request.generated_length for request in batched],
            "dynamic_equals_sequential": True,
            "http_status": response.status_code,
        }
        if torch.distributed.get_rank() == 0:
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
            if args.evidence:
                write_evidence(
                    args.evidence,
                    tutorial="06-inference-export",
                    command=sys.argv,
                    started_at=started_at,
                    metrics=metrics,
                )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
