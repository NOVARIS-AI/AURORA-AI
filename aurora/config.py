"""Configuration for AURORA model and reproducible training experiments."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 256
    tokenizer: str = "byte-v1"
    block_size: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.tokenizer == "byte-v1" and self.vocab_size != 256:
            raise ValueError("byte-v1 requires vocab_size=256.")
        if self.tokenizer == "sentencepiece-v1" and self.vocab_size < 300:
            raise ValueError("sentencepiece-v1 requires vocab_size >= 300 with byte fallback.")
        if self.tokenizer not in {"byte-v1", "sentencepiece-v1"}:
            raise ValueError("tokenizer must be byte-v1 or sentencepiece-v1.")
        if self.block_size < 2:
            raise ValueError("block_size must be at least 2.")
        if self.d_model < 1 or self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("Model dimensions and layer counts must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in values.items() if key in allowed})


TRAINING_CONFIG_KEYS = {
    "vocab_size",
    "block_size",
    "d_model",
    "n_heads",
    "n_layers",
    "dropout",
    "seed",
    "learning_rate",
    "batch_size",
    "steps",
    "validation_fraction",
    "eval_interval",
    "eval_batches",
}


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON experiment config and reject misspelled/unknown settings."""
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in training config {path}: {exc}") from exc
    if not isinstance(values, dict):
        raise ValueError("Training config must be a JSON object.")
    unknown = sorted(set(values) - TRAINING_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown training config key(s): {', '.join(unknown)}")
    return values
