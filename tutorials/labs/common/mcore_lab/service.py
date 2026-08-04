"""Small HTTP façade over the real MCoreEngine."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from flask import Flask, jsonify, request

from megatron.core.inference.common_inference_params import CommonInferenceParams


def create_app(engine) -> Flask:
    app = Flask(__name__)

    @app.post("/v1/generate")
    def generate():
        payload = request.get_json(force=True)
        prompts = payload.get("prompts")
        if not isinstance(prompts, list) or not prompts or not all(isinstance(x, str) for x in prompts):
            return jsonify({"error": "prompts must be a non-empty list of strings"}), 400
        max_new_tokens = int(payload.get("max_new_tokens", 8))
        if not 1 <= max_new_tokens <= 64:
            return jsonify({"error": "max_new_tokens must be in [1, 64]"}), 400
        started = time.perf_counter()
        # v0.10 deliberately retains completed requests for observability and
        # returns a live values-view of the whole completed pool.  A request/
        # response façade must expose only the entries added by this call.
        completed = list(
            engine.generate(
                prompts,
                common_inference_params=CommonInferenceParams(
                    num_tokens_to_generate=max_new_tokens,
                    top_k=int(payload.get("top_k", 1)),
                    top_p=float(payload.get("top_p", 0.0)),
                    temperature=float(payload.get("temperature", 1.0)),
                ),
            )
        )
        results = completed[-len(prompts) :]
        return jsonify(
            {
                "elapsed_seconds": time.perf_counter() - started,
                "results": [
                    {
                        "request_id": result.request_id,
                        "text": result.generated_text,
                        "generated_length": result.generated_length,
                        "status": result.status.name,
                    }
                    for result in results
                ],
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    from .inference_lab import GenerationTokenizer, build_engine
    from .runtime import Topology, initialize
    from .tokenizer import SentencePieceMegatronTokenizer

    initialize(Topology(), seed=1234)
    tokenizer = GenerationTokenizer(SentencePieceMegatronTokenizer(args.tokenizer))
    _, _, engine = build_engine(tokenizer)
    create_app(engine).run(host="127.0.0.1", port=args.port, threaded=False)


if __name__ == "__main__":
    main()
