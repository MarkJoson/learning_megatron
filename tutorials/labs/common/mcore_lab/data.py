"""Deterministic Hugging Face -> SentencePiece -> MCore IndexedDataset pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from megatron.core.datasets.indexed_dataset import (
    IndexedDataset,
    IndexedDatasetBuilder,
    get_bin_path,
    get_idx_path,
)

from . import DATASET_CONFIG, DATASET_ID, DATASET_REVISION
from .evidence import sha256_file, write_evidence
from .tokenizer import SentencePieceMegatronTokenizer

SELECTION_SEED = 20260803
LICENSE = "CC BY-SA 3.0 and GFDL; see the source URL in each record"


def normalize_text(text: str) -> str:
    lines = (" ".join(line.split()) for line in unicodedata.normalize("NFKC", text).splitlines())
    return "\n".join(line for line in lines if line).strip()


def stable_score(document_id: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}:{document_id}".encode()).hexdigest()


def sample_wikipedia(output_dir: Path, max_docs: int, scan_docs: int) -> list[dict[str, str]]:
    from datasets import load_dataset

    stream = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split="train",
        streaming=True,
        revision=DATASET_REVISION,
    )
    candidates: list[dict[str, str]] = []
    for row in stream:
        text = normalize_text(row["text"])
        if 256 <= len(text) <= 32768:
            candidates.append(
                {
                    "id": str(row["id"]),
                    "url": str(row["url"]),
                    "title": normalize_text(row["title"]),
                    "text": text,
                }
            )
        if len(candidates) >= scan_docs:
            break
    if len(candidates) < max_docs:
        raise RuntimeError(f"only found {len(candidates)} eligible documents")
    return sorted(candidates, key=lambda row: stable_score(row["id"]))[:max_docs]


def fixture_documents() -> list[dict[str, str]]:
    topics = (
        "并行计算把一个大任务拆成可以同时执行的小任务。",
        "神经网络通过反向传播计算参数对损失函数的梯度。",
        "语言模型根据已有词元预测下一个词元的概率分布。",
        "张量并行在多张显卡之间切分矩阵乘法的权重。",
        "流水线并行让不同设备负责神经网络的不同层。",
        "分布式检查点保存每个秩拥有的参数分片和元数据。",
        "混合专家模型只为每个词元激活少量专家网络。",
        "键值缓存避免自回归生成时重复计算历史注意力。",
    )
    return [
        {
            "id": f"fixture-{index:03d}",
            "url": "https://example.invalid/mcore-fixture",
            "title": f"Megatron 学习样本 {index}",
            "text": (sentence + "\n") * 80,
        }
        for index, sentence in enumerate(topics)
    ]


def write_corpus(output_dir: Path, documents: Iterable[dict[str, str]]) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "wikipedia-zh.jsonl"
    text_path = output_dir / "tokenizer-corpus.txt"
    manifest_rows = []
    with raw_path.open("w", encoding="utf-8") as raw, text_path.open("w", encoding="utf-8") as text:
        for row in documents:
            normalized = {**row, "text": normalize_text(row["text"])}
            raw.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            text.write(normalized["title"] + "\n" + normalized["text"] + "\n")
            manifest_rows.append(
                {
                    "id": normalized["id"],
                    "url": normalized["url"],
                    "split": split_for_id(normalized["id"]),
                    "text_sha256": hashlib.sha256(normalized["text"].encode()).hexdigest(),
                }
            )
    manifest = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "selection_seed": SELECTION_SEED,
        "license": LICENSE,
        "documents": manifest_rows,
        "files": {
            raw_path.name: sha256_file(raw_path),
            text_path.name: sha256_file(text_path),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def split_for_id(document_id: str) -> str:
    bucket = int(hashlib.sha256(document_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 90 else "validation" if bucket < 95 else "test"


def train_tokenizer(data_dir: Path, vocab_size: int) -> Path:
    import sentencepiece as spm

    prefix = data_dir / "mcore_zh"
    spm.SentencePieceTrainer.train(
        input=str(data_dir / "tokenizer-corpus.txt"),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        shuffle_input_sentence=False,
        input_sentence_size=0,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        user_defined_symbols=["<mask>"],
        hard_vocab_limit=False,
    )
    return prefix.with_suffix(".model")


def iter_jsonl(path: Path) -> Iterable[dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def build_index(data_dir: Path) -> Path:
    tokenizer = SentencePieceMegatronTokenizer(data_dir / "mcore_zh.model")
    prefix = data_dir / "wikipedia_zh_text_document"
    builder = IndexedDatasetBuilder(get_bin_path(str(prefix)), dtype=np.int32)
    for row in iter_jsonl(data_dir / "wikipedia-zh.jsonl"):
        ids = tokenizer.tokenize(row["title"] + "\n" + row["text"]).tolist()
        ids.append(tokenizer.eod)
        builder.add_document(torch.tensor(ids, dtype=torch.int64), [len(ids)])
    builder.finalize(get_idx_path(str(prefix)))
    return prefix


def verify(data_dir: Path, evidence_path: Path | None) -> dict[str, object]:
    started_at = time.time()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_path = data_dir / "wikipedia-zh.jsonl"
    text_path = data_dir / "tokenizer-corpus.txt"
    assert manifest["files"][raw_path.name] == sha256_file(raw_path)
    assert manifest["files"][text_path.name] == sha256_file(text_path)

    tokenizer = SentencePieceMegatronTokenizer(data_dir / "mcore_zh.model")
    prefix = data_dir / "wikipedia_zh_text_document"
    dataset = IndexedDataset(str(prefix), mmap=True)
    rows = list(iter_jsonl(raw_path))
    assert len(dataset) == len(rows) == len(manifest["documents"])
    first_expected = tokenizer.tokenize(rows[0]["title"] + "\n" + rows[0]["text"]).tolist()
    first_expected.append(tokenizer.eod)
    first_actual = dataset[0].astype(np.int64).tolist()
    assert first_actual == first_expected
    assert dataset.document_indices.tolist() == list(range(len(rows) + 1))
    metrics = {
        "documents": len(rows),
        "tokens": int(dataset.sequence_lengths.sum()),
        "vocab_size": tokenizer.vocab_size,
        "first_document_tokens": len(first_actual),
    }
    if evidence_path:
        write_evidence(
            evidence_path,
            tutorial="01-data-product",
            command=sys.argv,
            started_at=started_at,
            metrics=metrics,
            artifacts=[data_dir / "manifest.json", Path(get_idx_path(str(prefix)))],
        )
    return metrics


def verify_gpt_dataset(data_dir: Path, sequence_length: int = 128) -> dict[str, object]:
    """Exercise the real GPTDataset index builder, masks, labels and positions."""
    from megatron.core.datasets.blended_megatron_dataset_builder import (
        BlendedMegatronDatasetBuilder,
    )
    from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
    from megatron.core.datasets.utils import compile_helpers

    compile_helpers()
    tokenizer = SentencePieceMegatronTokenizer(data_dir / "mcore_zh.model")
    prefix = data_dir / "wikipedia_zh_text_document"
    document_count = len(IndexedDataset(str(prefix), mmap=True))
    fixture_only = document_count < 20
    config = GPTDatasetConfig(
        random_seed=SELECTION_SEED,
        sequence_length=sequence_length,
        blend=([str(prefix)], None),
        # An eight-document fixture cannot populate a 5% validation interval.
        # Asking the C++ index builder to oversample an empty split never makes
        # progress, so the offline smoke test intentionally builds train only.
        split="100,0,0" if fixture_only else "90,5,5",
        path_to_cache=str(data_dir / ("gpt-cache-fixture" if fixture_only else "gpt-cache")),
        tokenizer=tokenizer,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=True,
    )
    sizes = [32, None, None] if fixture_only else [32, 4, 4]
    train, validation, test = BlendedMegatronDatasetBuilder(
        GPTDataset, sizes, lambda: True, config
    ).build()
    assert train is not None
    sample = train[0]
    assert set(sample) == {"tokens", "labels", "loss_mask", "position_ids", "attention_mask"}
    assert sample["tokens"].shape == sample["labels"].shape == (sequence_length,)
    assert sample["position_ids"].shape == (sequence_length,)
    assert sample["attention_mask"].shape[-2:] == (sequence_length, sequence_length)
    assert torch.equal(sample["labels"][:-1], sample["tokens"][1:])
    metrics = {
        "train_samples": len(train),
        "validation_samples": 0 if validation is None else len(validation),
        "test_samples": 0 if test is None else len(test),
        "sequence_length": sequence_length,
        "keys": sorted(sample),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("tutorials/data/wiki-zh"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    sample = subparsers.add_parser("sample")
    sample.add_argument("--max-docs", type=int, default=4096)
    sample.add_argument("--scan-docs", type=int, default=8192)
    subparsers.add_parser("fixture")
    tokenizer = subparsers.add_parser("train-tokenizer")
    tokenizer.add_argument("--vocab-size", type=int, default=8000)
    subparsers.add_parser("build-index")
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--evidence", type=Path)
    gpt_parser = subparsers.add_parser("verify-gpt")
    gpt_parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args()

    if args.command == "sample":
        write_corpus(args.data_dir, sample_wikipedia(args.data_dir, args.max_docs, args.scan_docs))
    elif args.command == "fixture":
        write_corpus(args.data_dir, fixture_documents())
    elif args.command == "train-tokenizer":
        train_tokenizer(args.data_dir, args.vocab_size)
    elif args.command == "build-index":
        build_index(args.data_dir)
    elif args.command == "verify":
        print(json.dumps(verify(args.data_dir, args.evidence), ensure_ascii=False, indent=2))
    else:
        verify_gpt_dataset(args.data_dir, args.sequence_length)


if __name__ == "__main__":
    random.seed(SELECTION_SEED)
    main()
