"""AURORA research package with lazy model-runtime imports.

Data discovery, rights checks, and other lightweight utilities must remain
usable without installing the optional PyTorch training runtime.
"""
from __future__ import annotations

from typing import Any

__all__ = ["AuroraTransformer", "ByteTokenizer", "SentencePieceTokenizer", "ModelConfig"]


def __getattr__(name: str) -> Any:
    """Load model-related exports only when a caller explicitly requests them."""
    if name == "ModelConfig":
        from aurora.config import ModelConfig
        return ModelConfig
    if name == "AuroraTransformer":
        from aurora.model import AuroraTransformer
        return AuroraTransformer
    if name in {"ByteTokenizer", "SentencePieceTokenizer"}:
        from aurora.tokenizer import ByteTokenizer, SentencePieceTokenizer
        return {"ByteTokenizer": ByteTokenizer, "SentencePieceTokenizer": SentencePieceTokenizer}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
