"""Shared multimodal backbone scaffold for AURORA.

This module supplies trainable modality projectors and a shared sequence backbone.
It does not include image/audio/video feature encoders or claim those modalities
are end-to-end supported. Encoders must produce validated feature tensors first.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from aurora.config import ModelConfig


class AuroraMultimodalBackbone(nn.Module):
    """Fuse typed modality features into one trainable Transformer sequence."""

    def __init__(
        self,
        config: ModelConfig,
        modality_input_dims: Mapping[str, int],
    ) -> None:
        super().__init__()
        if not modality_input_dims:
            raise ValueError("At least one non-text modality projector is required.")
        names = list(modality_input_dims)
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Modality names must be non-empty strings.")
        if len(set(names)) != len(names):
            raise ValueError("Modality names must be unique.")
        if any(not isinstance(size, int) or size < 1 for size in modality_input_dims.values()):
            raise ValueError("Every modality input dimension must be a positive integer.")

        self.config = config
        self.modality_names = tuple(names)
        self.modality_to_id = {name: index + 1 for index, name in enumerate(names)}
        self.text_modality_id = 0
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.modality_embedding = nn.Embedding(len(names) + 1, config.d_model)
        self.projectors = nn.ModuleDict({
            name: nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, config.d_model),
            )
            for name, input_dim in modality_input_dims.items()
        })
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=4 * config.d_model,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.final_norm = nn.LayerNorm(config.d_model)
        self.text_output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialise)
        self.text_output.weight = self.token_embedding.weight

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed text token IDs and tag them as text segments."""
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a [batch, sequence] torch.long tensor.")
        if input_ids.size(1) < 1:
            raise ValueError("Text segments must not be empty.")
        tag = self.modality_embedding.weight[self.text_modality_id]
        return self.token_embedding(input_ids) + tag.view(1, 1, -1)

    def embed_modality(self, modality: str, features: torch.Tensor) -> torch.Tensor:
        """Project pre-encoded modality features into the shared hidden space."""
        if modality not in self.projectors:
            raise ValueError(f"Unsupported or unconfigured modality: {modality}")
        if features.ndim != 3:
            raise ValueError("features must have shape [batch, sequence, feature_dim].")
        if features.size(1) < 1:
            raise ValueError("Modality feature sequences must not be empty.")
        expected = self.projectors[modality][0].normalized_shape[0]
        if features.size(-1) != expected:
            raise ValueError(
                f"{modality} features must have final dimension {expected}, got {features.size(-1)}."
            )
        projected = self.projectors[modality](features)
        tag = self.modality_embedding.weight[self.modality_to_id[modality]]
        return projected + tag.view(1, 1, -1)

    def forward_embeds(
        self,
        inputs_embeds: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        """Run an already interleaved multimodal sequence through the shared core."""
        if inputs_embeds.ndim != 3:
            raise ValueError("inputs_embeds must have shape [batch, sequence, d_model].")
        batch, sequence, width = inputs_embeds.shape
        if batch < 1 or sequence < 1:
            raise ValueError("Multimodal input batch and sequence must not be empty.")
        if width != self.config.d_model:
            raise ValueError(f"Embedding width must equal d_model={self.config.d_model}.")
        if sequence > self.config.block_size:
            raise ValueError("Multimodal sequence exceeds configured block_size.")
        if attention_mask is not None:
            if attention_mask.shape != (batch, sequence):
                raise ValueError("attention_mask must have shape [batch, sequence].")
            if attention_mask.dtype not in (torch.bool, torch.long, torch.int32, torch.int64):
                raise ValueError("attention_mask must be a boolean or integer tensor.")

        positions = torch.arange(sequence, device=inputs_embeds.device)
        hidden = inputs_embeds + self.position_embedding(positions).unsqueeze(0)
        causal_mask = None
        if causal:
            causal_mask = torch.triu(
                torch.ones(sequence, sequence, device=inputs_embeds.device, dtype=torch.bool),
                diagonal=1,
            )
        padding_mask = None if attention_mask is None else attention_mask == 0
        hidden = self.blocks(hidden, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.final_norm(hidden)

    def text_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project shared hidden states to the baseline byte-token vocabulary."""
        if hidden.ndim != 3 or hidden.size(-1) != self.config.d_model:
            raise ValueError("hidden must have shape [batch, sequence, d_model].")
        return self.text_output(hidden)
