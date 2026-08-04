"""Build and execute a real TensorRT-LLM 0.17 engine from a tiny MCore v0.10 GPT."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import torch
import tensorrt_llm

# The TRT-LLM 0.10 image has one generic PretrainedConfig, whereas MCore v0.10
# names the model-specific config classes introduced by later TRT-LLM package
# layouts.  The 0.10 model classes use the same generic schema, so install
# conditional aliases before MCore builds its module-level conversion table.
from tensorrt_llm.models import PretrainedConfig

for _model_module, _config_name in (
    (tensorrt_llm.models.gpt, "GPTConfig"),
    (tensorrt_llm.models.llama, "LLaMAConfig"),
    (tensorrt_llm.models.falcon, "FalconConfig"),
):
    if not hasattr(_model_module, "config"):
        _model_module.config = types.SimpleNamespace(**{_config_name: PretrainedConfig})
if not hasattr(tensorrt_llm.models, "GemmaConfig"):
    tensorrt_llm.models.GemmaConfig = PretrainedConfig

from megatron.core.export.data_type import DataType
from megatron.core.export.export_config import ExportConfig
from megatron.core.export.model_type import ModelType
from megatron.core.export.trtllm.trtllm_helper import TRTLLMHelper
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig

from .evidence import write_evidence
from .runtime import Topology, initialize, shutdown


def build_model() -> GPTModel:
    config = TransformerConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=2,
        ffn_hidden_size=256,
        use_cpu_initialization=False,
        params_dtype=torch.float16,
        pipeline_dtype=torch.float16,
        fp16=True,
    )
    return GPTModel(
        config,
        get_gpt_layer_local_spec(),
        vocab_size=512,
        max_sequence_length=32,
        parallel_output=False,
        position_embedding_type="rope",
    ).cuda().half().eval()


def helper_for(model: GPTModel) -> TRTLLMHelper:
    interpolation = (
        model.rotary_pos_emb.seq_len_interpolation_factor
        if hasattr(model, "rotary_pos_emb")
        else None
    )
    return TRTLLMHelper(
        transformer_config=model.config,
        model_type=ModelType.gpt,
        position_embedding_type=model.position_embedding_type,
        max_position_embeddings=model.max_position_embeddings,
        rotary_percentage=model.rotary_percent,
        rotary_base=model.rotary_base,
        moe_tp_mode=2,
        multi_query_mode=False,
        activation="gelu",
        seq_len_interpolation_factor=interpolation,
        share_embeddings_and_output_weights=model.share_embeddings_and_output_weights,
    )


def generated_ids(engine_dir: Path, prompt: list[int], eos: int, pad: int) -> list[int]:
    from tensorrt_llm.runtime import ModelRunner

    runner = ModelRunner.from_dir(engine_dir=str(engine_dir), rank=0, debug_mode=False)
    parameters = {
        "batch_input_ids": [torch.tensor(prompt, dtype=torch.int32)],
        "end_id": eos,
        "pad_id": pad,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 0.0,
        "num_beams": 1,
        "return_dict": True,
        "output_sequence_lengths": True,
        "max_new_tokens": 4,
    }
    output = runner.generate(**parameters)
    output_ids = output["output_ids"] if isinstance(output, dict) else output
    sequence = output_ids[0, 0].detach().cpu().tolist()
    if isinstance(output, dict) and output.get("sequence_lengths") is not None:
        sequence_length = int(output["sequence_lengths"][0, 0].item())
        sequence = sequence[:sequence_length]
    return [int(token) for token in sequence]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.engine_dir.exists():
        raise FileExistsError(f"use a new --engine-dir: {args.engine_dir}")
    started_at = time.time()
    initialize(Topology(), seed=1234)
    try:
        model = build_model()
        prompt = [1, 17, 29, 41, 53, 65]
        input_ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
        positions = torch.arange(len(prompt), device="cuda").unsqueeze(0)
        mask = torch.triu(
            torch.ones((1, 1, len(prompt), len(prompt)), device="cuda", dtype=torch.bool),
            diagonal=1,
        )
        with torch.inference_mode():
            reference_logits = model(input_ids, positions, mask).float()
        reference_first = int(reference_logits[0, -1].argmax())

        helper = helper_for(model)
        weights, configs = helper.get_trtllm_pretrained_config_and_model_weights(
            model_state_dict=model.state_dict(),
            dtype=DataType.float16,
            export_config=ExportConfig(inference_tp_size=1),
        )
        if len(weights) != 1 or len(configs) != 1:
            raise AssertionError("TP=1 export must produce one weight/config pair")
        helper.build_and_save_engine(
            max_input_len=32,
            max_output_len=8,
            max_batch_size=4,
            engine_dir=str(args.engine_dir),
            trtllm_model_weights=weights[0],
            trtllm_model_config=configs[0],
            lora_ckpt_list=None,
            use_lora_plugin=None,
            max_lora_rank=64,
            lora_target_modules=None,
            max_prompt_embedding_table_size=0,
            paged_kv_cache=True,
            remove_input_padding=True,
            paged_context_fmha=False,
            use_refit=False,
            max_num_tokens=None,
            max_seq_len=40,
            opt_num_tokens=None,
            max_beam_width=1,
            tokens_per_block=32,
            multiple_profiles=False,
            gpt_attention_plugin="auto",
            gemm_plugin="auto",
        )
        sequence = generated_ids(args.engine_dir, prompt, eos=2, pad=0)
        generated = sequence[len(prompt) :]
        if len(generated) != 4:
            raise AssertionError(f"expected exactly 4 generated tokens, got {len(generated)}")
        first_generated = sequence[len(prompt)]
        if first_generated != reference_first:
            raise AssertionError(
                f"TensorRT first token {first_generated} != MCore first token {reference_first}"
            )
        engine_files = [path for path in args.engine_dir.rglob("*") if path.is_file()]
        metrics = {
            "tensorrt_llm_version": str(tensorrt_llm.__version__),
            "engine_files": len(engine_files),
            "engine_bytes": sum(path.stat().st_size for path in engine_files),
            "prompt_tokens": prompt,
            "generated_tokens": generated,
            "mcore_first_token": reference_first,
            "trtllm_first_token": first_generated,
            "top1_equal": True,
        }
        if torch.distributed.get_rank() == 0:
            print(json.dumps(metrics, indent=2))
            if args.evidence:
                write_evidence(
                    args.evidence,
                    tutorial="06-inference-export-trtllm",
                    command=sys.argv,
                    started_at=started_at,
                    metrics=metrics,
                )
    finally:
        shutdown()


if __name__ == "__main__":
    main()
