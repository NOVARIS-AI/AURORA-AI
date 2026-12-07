"""Timestamp-aware cross-modal fusion and paired-example alignment objectives.

This module operates on validated EncodedModality tensors. It performs no data
fetching, decoding, rights approval, or training orchestration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from aurora.multimodal_adapters import EncodedModality, ModalityAdapterError


@dataclass
class FusedMultimodalOutput:
    hidden_states: torch.Tensor
    attention_mask: torch.Tensor
    pooled: torch.Tensor
    modality_slices: dict[str, tuple[int, int]]


class CrossModalFusion(nn.Module):
    """Fuse synchronized or asynchronous modality sequences in one shared space.

    A bidirectional Transformer allows information to flow between modalities.
    Timestamp features are continuous and relative to each sample's earliest
    observed timestamp; missing timestamps receive no temporal offset.
    """

    def __init__(
        self,
        hidden_size: int,
        modality_names: Sequence[str],
        *,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
        max_sequence_length: int = 8192,
        time_frequencies: int = 8,
    ) -> None:
        super().__init__()
        names = tuple(modality_names)
        if not names or len(set(names)) != len(names) or any(not n for n in names):
            raise ValueError("modality_names must be unique, non-empty identifiers.")
        if hidden_size < 1 or n_heads < 1 or hidden_size % n_heads:
            raise ValueError("hidden_size must be positive and divisible by n_heads.")
        if n_layers < 1 or max_sequence_length < 1 or time_frequencies < 1:
            raise ValueError("Layer, sequence and frequency counts must be positive.")
        self.hidden_size = hidden_size
        self.modality_names = names
        self.modality_to_index = {name: i for i, name in enumerate(names)}
        self.max_sequence_length = max_sequence_length
        self.time_frequencies = time_frequencies
        self.modality_embedding = nn.Embedding(len(names), hidden_size)
        self.time_projection = nn.Sequential(
            nn.Linear(2 * time_frequencies, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=4 * hidden_size,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(hidden_size)

    def _time_features(
        self,
        encoded: EncodedModality,
        *,
        batch: int,
        sequence: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if encoded.timestamps_seconds is None:
            return torch.zeros(batch, sequence, self.hidden_size, device=device, dtype=dtype)
        times = encoded.timestamps_seconds.to(device=device, dtype=dtype)
        if times.ndim == 1:
            times = times.unsqueeze(0).expand(batch, -1)
        if times.shape != (batch, sequence):
            raise ModalityAdapterError("timestamps must align with the modality batch and sequence.")
        if not torch.isfinite(times).all() or torch.any(times < 0):
            raise ModalityAdapterError("timestamps must be finite and non-negative.")
        valid = encoded.attention_mask.to(device=device, dtype=torch.bool)
        masked = times.masked_fill(~valid, float("inf"))
        origin = masked.amin(dim=1, keepdim=True)
        origin = torch.where(torch.isfinite(origin), origin, torch.zeros_like(origin))
        relative = (times - origin).clamp_min(0)
        scales = torch.logspace(0, 4, self.time_frequencies, device=device, dtype=dtype)
        phase = relative.unsqueeze(-1) / scales
        features = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        return self.time_projection(features)

    def forward(self, modalities: Sequence[EncodedModality]) -> FusedMultimodalOutput:
        if not modalities:
            raise ModalityAdapterError("At least one encoded modality is required.")
        batch = None
        device = None
        dtype = None
        segments = []
        masks = []
        spans: dict[str, tuple[int, int]] = {}
        offset = 0
        seen = set()
        for item in modalities:
            item.validate(expected_hidden_size=self.hidden_size)
            if item.modality not in self.modality_to_index:
                raise ModalityAdapterError(f"Unconfigured fusion modality: {item.modality}")
            if item.modality in seen:
                raise ModalityAdapterError(f"Duplicate modality segment: {item.modality}")
            seen.add(item.modality)
            current_batch, length, _ = item.embeddings.shape
            if length < 1:
                raise ModalityAdapterError("Empty modality segments are not supported.")
            if batch is None:
                batch, device, dtype = current_batch, item.embeddings.device, item.embeddings.dtype
            if current_batch != batch or item.embeddings.device != device or item.embeddings.dtype != dtype:
                raise ModalityAdapterError("All modality segments must share batch, device and dtype.")
            tag = self.modality_embedding.weight[self.modality_to_index[item.modality]]
            time = self._time_features(item, batch=batch, sequence=length,
                                       device=device, dtype=dtype)
            segments.append(item.embeddings + tag.view(1, 1, -1) + time)
            masks.append(item.attention_mask.to(device=device, dtype=torch.bool))
            spans[item.modality] = (offset, offset + length)
            offset += length
        if offset > self.max_sequence_length:
            raise ModalityAdapterError("Fused sequence exceeds max_sequence_length.")
        values = torch.cat(segments, dim=1)
        mask = torch.cat(masks, dim=1)
        if not mask.any(dim=1).all():
            raise ModalityAdapterError("Every fused sample must contain at least one valid token.")
        hidden = self.fusion(values, src_key_padding_mask=~mask)
        hidden = self.norm(hidden)
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return FusedMultimodalOutput(hidden, mask, pooled, spans)


def symmetric_cross_modal_alignment_loss(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE for paired examples; batch index defines positive pairs."""
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("Paired embeddings must have matching [batch, hidden] shapes.")
    if left.size(0) < 2 or left.size(1) < 1:
        raise ValueError("Alignment requires at least two paired examples.")
    if not left.is_floating_point() or not right.is_floating_point():
        raise ValueError("Alignment embeddings must be floating-point tensors.")
    if left.device != right.device or left.dtype != right.dtype:
        raise ValueError("Paired embeddings must share device and dtype.")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Alignment embeddings must be finite.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")
    a = F.normalize(left, dim=-1)
    b = F.normalize(right, dim=-1)
    logits = (a @ b.transpose(0, 1)) / temperature
    labels = torch.arange(left.size(0), device=left.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
