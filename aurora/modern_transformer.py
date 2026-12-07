"""Experimental modern dense Transformer candidate for AURORA.

This is an independently initialized research architecture, not a pretrained
checkpoint and not a replacement for the stable byte-v1 baseline.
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


@dataclass(frozen=True)
class ModernTransformerConfig:
    vocab_size: int = 256
    block_size: int = 512
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden_size: int = 704
    dropout: float = 0.0
    rope_theta: float = 10_000.0
    tokenizer: str = "byte-v1"
    target_parameters: int = 1
    max_parameters: int = 75_000_000

    def __post_init__(self) -> None:
        if self.vocab_size < 2 or self.block_size < 2:
            raise ValueError("vocab_size and block_size must both be at least 2.")
        if min(self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.ffn_hidden_size) < 1:
            raise ValueError("All model dimensions must be positive.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads for grouped-query attention.")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 1:
            raise ValueError("rope_theta must be finite and greater than 1.")
        if self.target_parameters < 1 or self.max_parameters < self.target_parameters:
            raise ValueError("Parameter budget must be positive and max_parameters >= target_parameters.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_width(self) -> int:
        return self.n_kv_heads * self.head_dim

    def estimated_parameter_count(self) -> int:
        """Exact count for this implementation with tied embeddings and bias-free projections."""
        embedding = self.vocab_size * self.d_model
        attention_per_layer = 2 * self.d_model * (self.d_model + self.kv_width)
        swiglu_per_layer = 3 * self.d_model * self.ffn_hidden_size
        norms_per_layer = 2 * self.d_model
        final_norm = self.d_model
        return embedding + self.n_layers * (
            attention_per_layer + swiglu_per_layer + norms_per_layer
        ) + final_norm

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ModernTransformerConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Modern model configuration must be a JSON object.")
        model_values = values.get("model", values)
        allowed = cls.__dataclass_fields__.keys()
        unknown = sorted(set(model_values) - set(allowed))
        if unknown:
            raise ValueError(f"Unknown modern model config keys: {', '.join(unknown)}")
        return cls(**model_values)


class RMSNorm(nn.Module):
    """Root-mean-square normalization with FP32 variance accumulation."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        variance = value.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = value * torch.rsqrt(variance + self.eps).to(dtype=value.dtype)
        return normalized * self.weight


def _apply_rotary(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even = value[..., ::2]
    odd = value[..., 1::2]
    rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
    return value * cos + rotated * sin


class RotaryEmbedding(nn.Module):
    """RoPE frequencies computed in FP32 for the current sequence length."""

    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inverse_frequencies", inverse, persistent=False)

    def forward(self, sequence_length: int, *, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(sequence_length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inverse_frequencies.to(device=device))
        angles = torch.repeat_interleave(frequencies, repeats=2, dim=-1)
        return (
            angles.cos()[None, None, :, :].to(dtype=dtype),
            angles.sin()[None, None, :, :].to(dtype=dtype),
        )


class GroupedQueryAttention(nn.Module):
    """Causal grouped-query attention using PyTorch scaled-dot-product attention."""

    def __init__(self, config: ModernTransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.groups = config.n_heads // config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.query = nn.Linear(config.d_model, config.d_model, bias=False)
        self.key = nn.Linear(config.d_model, config.kv_width, bias=False)
        self.value = nn.Linear(config.d_model, config.kv_width, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rotary = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = hidden.shape
        query = self.query(hidden).view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.key(hidden).view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        value = self.value(hidden).view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary(sequence, device=hidden.device, dtype=query.dtype)
        query = _apply_rotary(query, cos, sin)
        key = _apply_rotary(key, cos, sin)
        if self.groups > 1:
            key = key.repeat_interleave(self.groups, dim=1)
            value = value.repeat_interleave(self.groups, dim=1)
        attended = F.scaled_dot_product_attention(
            query, key, value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, width)
        return self.output(attended)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, hidden_size: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden_size, bias=False)
        self.value = nn.Linear(d_model, hidden_size, bias=False)
        self.down = nn.Linear(hidden_size, d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.value(hidden))


class ModernTransformerBlock(nn.Module):
    def __init__(self, config: ModernTransformerConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model)
        self.attention = GroupedQueryAttention(config)
        self.feed_forward_norm = RMSNorm(config.d_model)
        self.feed_forward = SwiGLU(config.d_model, config.ffn_hidden_size)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.residual_dropout(self.attention(self.attention_norm(hidden)))
        hidden = hidden + self.residual_dropout(self.feed_forward(self.feed_forward_norm(hidden)))
        return hidden


class AuroraModernTransformer(nn.Module):
    """Experimental decoder-only model using RMSNorm, RoPE, GQA and SwiGLU."""

    def __init__(self, config: ModernTransformerConfig) -> None:
        super().__init__()
        estimated = config.estimated_parameter_count()
        if estimated > config.max_parameters:
            raise ValueError(
                f"Estimated model has {estimated:,} parameters, exceeding configured maximum "
                f"{config.max_parameters:,}."
            )
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([ModernTransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize)
        self.output.weight = self.token_embedding.weight
        count = self.parameter_count()
        if count != estimated:
            raise RuntimeError(
                f"Instantiated parameter count {count:,} does not match config estimate {estimated:,}."
            )

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def parameter_count(self, trainable_only: bool = False) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )

    def forward_embeddings(
        self,
        embeddings: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run pre-encoded modality sequences through the shared Transformer backbone.

        Embeddings must already be projected to d_model by a modality-specific encoder.
        This first integration accepts unpadded sequences only; padding masks and
        modality-aware temporal attention are deliberately not silently ignored.
        """
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise ValueError("embeddings must have shape [batch, sequence, d_model].")
        batch, sequence, width = embeddings.shape
        if batch < 1 or sequence < 1 or width != self.config.d_model:
            raise ValueError("Embedded input dimensions must be non-empty and match d_model.")
        if sequence > self.config.block_size:
            raise ValueError("Embedded input sequence exceeds configured block_size.")
        if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
            raise ValueError("embeddings must be finite floating-point values.")
        hidden = self.encode_embeddings(embeddings)
        logits = self.output(hidden)
        loss = None
        if targets is not None:
            if targets.shape != (batch, sequence) or targets.dtype != torch.long:
                raise ValueError("targets must be torch.long and match embedded [batch, sequence].")
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss

    def encode_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return shared-backbone hidden states for modality-specific output decoders."""
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise ValueError("embeddings must have shape [batch, sequence, d_model].")
        batch, sequence, width = embeddings.shape
        if batch < 1 or sequence < 1 or width != self.config.d_model:
            raise ValueError("Embedded input dimensions must be non-empty and match d_model.")
        if sequence > self.config.block_size:
            raise ValueError("Embedded input sequence exceeds configured block_size.")
        if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
            raise ValueError("embeddings must be finite floating-point values.")
        hidden = embeddings
        for block in self.blocks:
            hidden = block(hidden)
        return self.final_norm(hidden)

    def encode_multimodal(self, modalities: list[Any]) -> torch.Tensor:
        """Fuse unpadded encoded modalities and return hidden states for output heads."""
        if not isinstance(modalities, list) or not modalities:
            raise ValueError("modalities must be a non-empty list of EncodedModality values.")
        parts = []
        reference = None
        for item in modalities:
            validate = getattr(item, "validate", None)
            embeddings = getattr(item, "embeddings", None)
            mask = getattr(item, "attention_mask", None)
            if not callable(validate) or not isinstance(embeddings, torch.Tensor):
                raise ValueError("Each modality must implement the EncodedModality contract.")
            validate(expected_hidden_size=self.config.d_model)
            if not isinstance(mask, torch.Tensor) or not bool(torch.all(mask == 1)):
                raise ValueError("Padded modality sequences are not supported by this integration yet.")
            if reference is None:
                reference = (embeddings.shape[0], embeddings.device, embeddings.dtype)
            elif (embeddings.shape[0], embeddings.device, embeddings.dtype) != reference:
                raise ValueError("All modality sequences must share batch size, device and dtype.")
            parts.append(embeddings)
        return self.encode_embeddings(torch.cat(parts, dim=1))

    def generate_multimodal(
        self,
        modalities: list[Any],
        *,
        target_modality: str,
        generator_registry: Any,
        metadata: dict[str, Any] | None = None,
        constraints: dict[str, Any] | None = None,
    ) -> Any:
        """Fuse input modalities and route shared states to a native output head."""
        from aurora.multimodal_generation import GenerationRequest

        hidden = self.encode_multimodal(modalities)
        request = GenerationRequest(
            modality=target_modality,
            hidden_states=hidden,
            metadata=metadata or {},
            constraints=constraints or {},
        )
        return generator_registry.generate(request)

    def forward_multimodal(
        self,
        modalities: list[Any],
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Concatenate aligned modality token sequences and process them jointly.

        This is an initial shared-backbone integration point, not a complete
        multimodal objective. It requires equal batch/device/dtype and all-valid
        positions; padding, asynchronous stream fusion and timestamp-aware
        attention are rejected/deferred rather than silently discarded.
        """
        hidden = self.encode_multimodal(modalities)
        logits = self.output(hidden)
        loss = None
        if targets is not None:
            if targets.shape != hidden.shape[:2] or targets.dtype != torch.long:
                raise ValueError("targets must be torch.long and match fused [batch, sequence].")
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a [batch, sequence] torch.long tensor.")
        batch, sequence = input_ids.shape
        if batch < 1 or sequence < 1:
            raise ValueError("Input batch and sequence must not be empty.")
        if sequence > self.config.block_size:
            raise ValueError("Input sequence exceeds configured block_size.")
        if targets is not None and (
            targets.shape != input_ids.shape or targets.dtype != torch.long
        ):
            raise ValueError("targets must be torch.long and match input_ids shape.")
        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.output(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
            )
        return logits, loss
