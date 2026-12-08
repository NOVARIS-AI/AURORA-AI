"""Configurable ~70M-class AURORA decoder-only Transformer.

This is a scalable text backbone using the repository's existing UTF-8 byte
tokenizer. It is an architecture implementation, not a pretrained model.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ScalableModelConfig:
    vocab_size: int = 256
    block_size: int = 2048
    d_model: int = 640
    n_heads: int = 10
    n_layers: int = 14
    ff_multiplier: int = 4
    dropout: float = 0.1
    tokenizer: str = "byte-v1"
    target_parameters: int = 70_000_000
    max_parameters: int = 75_000_000
    gradient_checkpointing: bool = True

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
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.ff_multiplier < 1:
            raise ValueError("ff_multiplier must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.target_parameters < 1 or self.max_parameters < self.target_parameters:
            raise ValueError("Parameter budget must be positive and max_parameters >= target_parameters.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ScalableModelConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Model configuration must be a JSON object.")
        model_values = values.get("model", values)
        allowed = cls.__dataclass_fields__.keys()
        unknown = sorted(set(model_values) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown scalable model config keys: {', '.join(unknown)}")
        return cls(**model_values)


class AuroraScalableTransformer(nn.Module):
    """Decoder-only Transformer with tied embeddings and optional activation checkpointing."""

    def __init__(self, config: ScalableModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = config.gradient_checkpointing
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.ff_multiplier * config.d_model,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialise)
        self.output.weight = self.token_embedding.weight

        count = self.parameter_count()
        if count > config.max_parameters:
            raise ValueError(
                f"Model has {count:,} parameters, exceeding configured maximum "
                f"{config.max_parameters:,}."
            )

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def parameter_count(self, trainable_only: bool = False) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a [batch, sequence] torch.long tensor.")
        batch, sequence = input_ids.shape
        if batch < 1 or sequence < 1:
            raise ValueError("Input batch and sequence must not be empty.")
        if sequence > self.config.block_size:
            raise ValueError("Input sequence exceeds configured block_size.")
        if targets is not None:
            if targets.shape != input_ids.shape or targets.dtype != torch.long:
                raise ValueError("targets must be torch.long and match input_ids shape.")

        positions = torch.arange(sequence, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions).unsqueeze(0)
        causal_mask = torch.triu(
            torch.ones(sequence, sequence, device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and hidden.requires_grad:
                hidden = checkpoint(block, hidden, src_mask=causal_mask, use_reentrant=False)
            else:
                hidden = block(hidden, src_mask=causal_mask)
        logits = self.output(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        return logits, loss


    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int | None = 40,
    ) -> torch.Tensor:
        """Autoregressively generate tokenizer-native IDs from a trained checkpoint."""
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or input_ids.size(0) < 1 or input_ids.size(1) < 1:
            raise ValueError("input_ids must be a non-empty [batch, sequence] torch.long tensor.")
        if input_ids.min() < 0 or input_ids.max() >= self.config.vocab_size:
            raise ValueError("input_ids contain token IDs outside the configured vocabulary.")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative.")
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise ValueError("top_k must be a positive integer or None.")
        was_training = self.training
        self.eval()
        result = input_ids
        for _ in range(max_new_tokens):
            context = result[:, -self.config.block_size:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None:
                    cutoff = torch.topk(next_logits, min(top_k, self.config.vocab_size), dim=-1).values[:, -1:]
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                next_token = torch.multinomial(torch.softmax(next_logits, dim=-1), num_samples=1)
            result = torch.cat((result, next_token), dim=1)
        self.train(was_training)
        return result
