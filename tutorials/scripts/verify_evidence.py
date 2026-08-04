#!/usr/bin/env python3
"""Reject partial, fixture-only, CPU, or wrong-topology tutorial evidence."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "tutorials" / "evidence"
COMMIT = "7ee599a25ca15f042c1087176b73ebddb0566d02"


def load(relative: str) -> dict:
    path = EVIDENCE / relative
    if not path.is_file():
        raise AssertionError(f"missing evidence: {path.relative_to(ROOT)}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "pass" or report.get("source_commit") != COMMIT:
        raise AssertionError(f"failed or wrong-source evidence: {path.relative_to(ROOT)}")
    gpu = report.get("gpu")
    if not gpu or tuple(gpu.get("capability", (0, 0))) < (8, 9):
        raise AssertionError(f"evidence is not an Ada-or-newer GPU run: {path.relative_to(ROOT)}")
    return report


def main() -> None:
    data = load("tutorial-01/run-manifest.json")
    assert data["tutorial"] == "01-data-product"
    assert data["metrics"]["documents"] == 4096
    load("tutorial-01/acceptance.json")

    trainer = load("tutorial-02/run-manifest.json")
    assert trainer["tutorial"] == "02-single-gpu-trainer"
    assert trainer["metrics"]["steps"] >= 200
    assert trainer["metrics"]["loss_ratio"] <= 0.70

    topology_cases = {
        "dp8_distopt": {"distributed_optimizer": True, "activation_recompute": True},
        "tp2_sp": {"sequence_parallel": True},
        "tp2_pp2": {},
        "tp2_pp2_vpp2": {},
        "tp2_cp2": {},
        "fsdp8": {"mcore_fsdp": True},
    }
    for name, expected_features in topology_cases.items():
        report = load(f"tutorial-03/{name}.json")
        assert report["tutorial"] == "03-eight-gpu-parallelism"
        assert report["metrics"]["topology"]["world_size"] == 8
        for feature, expected in expected_features.items():
            assert report["metrics"]["features"][feature] is expected
    load("tutorial-03/acceptance.json")

    for kind in ("plugin", "fp8", "bert", "t5", "mamba"):
        report = load(f"tutorial-04/{kind}.json")
        assert report["tutorial"] == "04-model-plugins"
        assert report["metrics"]["kind"] == kind
    assert load("tutorial-04/recompute.json")["metrics"]["features"][
        "activation_recompute"
    ]
    assert load("tutorial-04/cuda_graph.json")["metrics"]["features"]["cuda_graph"]
    moe = load("tutorial-04/moe-ep4-etp2.json")
    assert moe["metrics"]["topology"]["world_size"] == 8
    assert moe["metrics"]["moe"]["nonzero_expert_gradient_elements_all_ranks"] > 0
    first_route = moe["metrics"]["moe"]["first_router_observation"]
    assert first_route["assignments"] == first_route["expected"]
    load("tutorial-04/acceptance-local.json")
    load("tutorial-04/acceptance-super.json")

    checkpoint = load("tutorial-05/run-manifest.json")
    assert checkpoint["metrics"]["save_topology"] == {"tp": 2, "pp": 2, "dp": 2}
    assert checkpoint["metrics"]["load_topology"] == {"tp": 1, "pp": 1, "dp": 8}
    assert checkpoint["metrics"]["corrupt_load_error"]
    load("tutorial-05/acceptance.json")

    inference = load("tutorial-06/inference.json")
    assert inference["metrics"]["kv_cache_max_abs_diff"] <= 1e-4
    assert inference["metrics"]["dynamic_equals_sequential"] is True
    modelopt = load("tutorial-06/modelopt.json")
    assert modelopt["metrics"]["logits_cosine"] >= 0.98
    trtllm = load("tutorial-06/trtllm.json")
    assert trtllm["metrics"]["top1_equal"] is True
    assert trtllm["metrics"]["engine_files"] > 0
    assert trtllm["metrics"]["engine_bytes"] > 0
    assert trtllm["metrics"]["tensorrt_llm_version"].startswith("0.17.")
    assert len(trtllm["metrics"]["generated_tokens"]) == 4
    load("tutorial-06/acceptance-inference.json")
    load("tutorial-06/acceptance-export.json")

    print("tutorial GPU evidence passed: 6 tutorials, 27 component/final reports")


if __name__ == "__main__":
    main()
