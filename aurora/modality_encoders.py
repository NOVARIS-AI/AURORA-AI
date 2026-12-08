"""Trainable encoder building blocks for AURORA's non-text modality families.

These are small randomly initialised research components, not pretrained systems.
They provide tensor-to-feature paths; decoding files, task objectives, datasets,
and reliable task performance remain separate requirements.
"""
from __future__ import annotations

import torch
from torch import nn

from aurora.vision import AuroraVisionEncoder


class AuroraAudioEncoder(nn.Module):
    """Convert mono/stereo waveform batches into time-ordered feature tokens."""

    def __init__(self, *, embed_dim: int = 128, hop_size: int = 320) -> None:
        super().__init__()
        if embed_dim < 4 or hop_size < 1:
            raise ValueError("embed_dim must be >= 4 and hop_size must be positive.")
        self.hop_size = hop_size
        self.frontend = nn.Sequential(
            nn.Conv1d(2, embed_dim // 2, kernel_size=hop_size, stride=hop_size),
            nn.GELU(),
            nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Accept [B,T] mono or [B,C,T] audio with C in {1,2}; return [B,S,D]."""
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        if waveform.ndim != 3 or waveform.size(1) not in (1, 2):
            raise ValueError("waveform must have shape [B,T] or [B,1|2,T].")
        if waveform.size(0) < 1 or waveform.size(-1) < self.hop_size:
            raise ValueError("waveform batch must be non-empty and contain at least one audio hop.")
        if not waveform.is_floating_point() or not torch.isfinite(waveform).all():
            raise ValueError("waveform must contain finite floating-point samples.")
        if waveform.size(1) == 1:
            waveform = waveform.expand(-1, 2, -1)
        tokens = self.frontend(waveform).transpose(1, 2)
        return self.norm(tokens)


class AuroraVideoEncoder(nn.Module):
    """Encode sampled video frames with a shared vision encoder and temporal mixing."""

    def __init__(
        self,
        *,
        image_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 128,
        temporal_layers: int = 2,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if embed_dim % n_heads:
            raise ValueError("embed_dim must be divisible by n_heads.")
        if temporal_layers < 1:
            raise ValueError("temporal_layers must be positive.")
        self.vision = AuroraVisionEncoder(
            image_size=image_size, patch_size=patch_size, embed_dim=embed_dim
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, batch_first=True,
            dim_feedforward=4 * embed_dim, activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=temporal_layers)
        self.time_embedding = nn.Embedding(2048, embed_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Accept [B,T,3,H,W] sampled RGB frames and return [B,T,D] temporal tokens."""
        if frames.ndim != 5 or frames.size(2) != 3:
            raise ValueError("frames must have shape [B,T,3,H,W].")
        batch, count, channels, height, width = frames.shape
        if batch < 1 or count < 1 or count > 2048:
            raise ValueError("video must contain between 1 and 2048 frames per sample.")
        visual = self.vision(frames.reshape(batch * count, channels, height, width))
        frame_tokens = visual[:, 0, :].reshape(batch, count, -1)
        times = torch.arange(count, device=frames.device)
        return self.temporal(frame_tokens + self.time_embedding(times).unsqueeze(0))


class AuroraStructuredEncoder(nn.Module):
    """Encode numeric table, scientific, sensor, or geospatial feature sequences."""

    def __init__(self, *, input_dim: int, embed_dim: int = 128) -> None:
        super().__init__()
        if input_dim < 1 or embed_dim < 1:
            raise ValueError("input_dim and embed_dim must be positive.")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Accept [B,S,F] numeric features; callers must encode units/schema explicitly."""
        if values.ndim != 3 or values.size(-1) != self.input_dim:
            raise ValueError(f"values must have shape [B,S,{self.input_dim}].")
        if values.size(0) < 1 or values.size(1) < 1:
            raise ValueError("structured feature sequences must be non-empty.")
        if not values.is_floating_point() or not torch.isfinite(values).all():
            raise ValueError("structured features must be finite floating-point values.")
        return self.network(values)


class AuroraSymbolicEncoder(nn.Module):
    """Encode byte-token sequences for code, mathematics, documents, and text-like traces."""

    def __init__(self, *, embed_dim: int = 128, vocab_size: int = 256) -> None:
        super().__init__()
        if vocab_size < 2 or embed_dim < 1:
            raise ValueError("vocab_size must be >=2 and embed_dim positive.")
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.position = nn.Embedding(4096, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2 or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a [B,S] torch.long tensor.")
        batch, length = token_ids.shape
        if batch < 1 or length < 1 or length > 4096:
            raise ValueError("symbolic sequence length must be between 1 and 4096.")
        if token_ids.min() < 0 or token_ids.max() >= self.embedding.num_embeddings:
            raise ValueError(f"token IDs are outside the allowed range [0,{self.embedding.num_embeddings - 1}].")
        positions = torch.arange(length, device=token_ids.device)
        return self.norm(self.embedding(token_ids) + self.position(positions).unsqueeze(0))


class AuroraSpatialEncoder(nn.Module):
    """Encode typed coordinate/action feature sequences after unit normalisation."""

    def __init__(self, *, coordinate_feature_dim: int, embed_dim: int = 128) -> None:
        super().__init__()
        self.features = AuroraStructuredEncoder(
            input_dim=coordinate_feature_dim, embed_dim=embed_dim
        )
        self.kind_embedding = nn.Embedding(32, embed_dim)

    def forward(self, coordinates: torch.Tensor, kind_ids: torch.Tensor) -> torch.Tensor:
        if kind_ids.shape != coordinates.shape[:2] or kind_ids.dtype != torch.long:
            raise ValueError("kind_ids must be [B,S] long tensor matching coordinate sequence.")
        if kind_ids.numel() and (kind_ids.min() < 0 or kind_ids.max() >= 32):
            raise ValueError("kind_ids must be in the range [0,31].")
        return self.features(coordinates) + self.kind_embedding(kind_ids)


class AuroraGraphEncoder(nn.Module):
    """Encode node feature sequences with optional edge-aware adjacency masking."""

    def __init__(self, *, node_feature_dim: int, embed_dim: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        if embed_dim % n_heads:
            raise ValueError("embed_dim must be divisible by n_heads.")
        self.project = AuroraStructuredEncoder(
            input_dim=node_feature_dim, embed_dim=embed_dim
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, batch_first=True,
            dim_feedforward=4 * embed_dim, activation="gelu",
        )
        self.message_passing = nn.TransformerEncoder(layer, num_layers=1)

    def forward(
        self,
        node_features: torch.Tensor,
        *,
        adjacency_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nodes = self.project(node_features)
        if adjacency_mask is not None:
            if adjacency_mask.shape != node_features.shape[:2] + node_features.shape[:2][1:]:
                # Expected [B,N,N], written explicitly below for a clear error.
                if adjacency_mask.shape != (node_features.size(0), node_features.size(1), node_features.size(1)):
                    raise ValueError("adjacency_mask must have shape [B,N,N].")
            if adjacency_mask.dtype != torch.bool:
                raise ValueError("adjacency_mask must be boolean; True means blocked.")
            # Transformer masks are shared across the batch here; per-example graph masks
            # are applied one sample at a time to preserve exact graph structure.
            outputs = []
            for index in range(nodes.size(0)):
                outputs.append(self.message_passing(
                    nodes[index:index + 1],
                    mask=adjacency_mask[index],
                ))
            return torch.cat(outputs, dim=0)
        return self.message_passing(nodes)
