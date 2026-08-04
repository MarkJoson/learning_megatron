"""A minimal SentencePiece adapter implementing MCore's tokenizer contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from megatron.core.datasets.megatron_tokenizer import MegatronTokenizer


class SentencePieceMegatronTokenizer(MegatronTokenizer):
    def __init__(self, model_path: str | Path):
        from sentencepiece import SentencePieceProcessor

        self.model_path = str(Path(model_path).resolve())
        self.processor = SentencePieceProcessor(model_file=self.model_path)
        super().__init__(self.model_path)

    def tokenize(self, text: str) -> np.ndarray:
        return np.asarray(self.processor.encode(text, out_type=int), dtype=np.int64)

    def detokenize(self, ids: np.ndarray | list[int]) -> str:
        return self.processor.decode([int(token_id) for token_id in ids])

    @property
    def vocab(self) -> dict[str, int]:
        return {
            self.processor.id_to_piece(index): index
            for index in range(self.processor.get_piece_size())
        }

    @property
    def inv_vocab(self) -> dict[int, str]:
        return {
            index: self.processor.id_to_piece(index)
            for index in range(self.processor.get_piece_size())
        }

    @property
    def vocab_size(self) -> int:
        return self.processor.get_piece_size()

    @property
    def pad(self) -> int:
        return self.processor.pad_id()

    @property
    def bos(self) -> int:
        return self.processor.bos_id()

    @property
    def eos(self) -> int:
        return self.processor.eos_id()

    @property
    def eod(self) -> int:
        return self.eos

    @property
    def mask(self) -> int:
        token_id = self.processor.piece_to_id("<mask>")
        if token_id == self.processor.unk_id():
            raise RuntimeError("SentencePiece model does not contain <mask>")
        return token_id
