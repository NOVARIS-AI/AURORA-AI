"""Versioned tokenizers used by AURORA's native training pipelines."""
from __future__ import annotations

from pathlib import Path


class ByteTokenizer:
    """Transparent UTF-8 byte tokenizer: every byte maps to one ID in [0,255]."""

    name = "byte-v1"
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        values = bytes(int(token_id) for token_id in token_ids)
        return values.decode("utf-8", errors="replace")


class SentencePieceTokenizer:
    """SentencePiece tokenizer loaded from a versioned, hash-addressed model file."""

    name = "sentencepiece-v1"

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"SentencePiece model file is missing or empty: {path}")
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise RuntimeError("Install SentencePiece with: pip install -e '.[tokenization]'") from exc
        self.model_path = path.resolve()
        self.processor = spm.SentencePieceProcessor(model_file=str(self.model_path))
        self.vocab_size = int(self.processor.get_piece_size())
        if self.vocab_size < 300:
            raise ValueError("SentencePiece model must contain at least 300 pieces with byte fallback.")

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be text.")
        return list(self.processor.encode(text, out_type=int))

    def decode(self, token_ids: list[int]) -> str:
        return str(self.processor.decode([int(token_id) for token_id in token_ids]))
