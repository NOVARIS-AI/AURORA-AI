"""Configuration for the small AURORA decoder-only Transformer."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 256
    block_size: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size != 256:
            raise ValueError("The baseline ByteTokenizer requires vocab_size=256.")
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
