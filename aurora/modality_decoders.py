"""Initial trainable output heads for AURORA modality families.

These heads map shared hidden features to modality-shaped predictions. They are
randomly initialised scaffolds: file codecs, autoregressive generation policies,
conditioning, and task evaluation are still required for real-world generation.
"""
from __future__ import annotations

import torch
from torch import nn


class AuroraByteDecoder(nn.Module):
    """Project shared hidden tokens to the 256-way UTF-8 byte vocabulary."""

    def __init__(self, *, hidden_dim: int, vocab_size: int = 256) -> None:
        super().__init__()
        if hidden_dim < 1 or vocab_size != 256:
            raise ValueError("hidden_dim must be positive and vocab_size must be 256.")
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.size(-1) != self.output.in_features:
            raise ValueError("hidden must have shape [B,S,hidden_dim].")
        return self.output(hidden)


class AuroraImagePatchDecoder(nn.Module):
    """Predict flattened RGB patches from shared hidden tokens."""

    def __init__(self, *, hidden_dim: int, patch_size: int = 16, channels: int = 3) -> None:
        super().__init__()
        if hidden_dim < 1 or patch_size < 1 or channels not in (1, 3, 4):
            raise ValueError("invalid image decoder dimensions.")
        self.patch_size = patch_size
        self.channels = channels
        self.output = nn.Linear(hidden_dim, patch_size * patch_size * channels)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.size(-1) != self.output.in_features:
            raise ValueError("hidden must have shape [B,S,hidden_dim].")
        return self.output(hidden).reshape(
            hidden.size(0), hidden.size(1), self.channels, self.patch_size, self.patch_size
        )


class AuroraAudioFrameDecoder(nn.Module):
    """Predict short waveform chunks from shared temporal feature tokens."""

    def __init__(self, *, hidden_dim: int, samples_per_token: int = 320, channels: int = 1) -> None:
        super().__init__()
        if hidden_dim < 1 or samples_per_token < 1 or channels not in (1, 2):
            raise ValueError("invalid audio decoder dimensions.")
        self.samples_per_token = samples_per_token
        self.channels = channels
        self.output = nn.Linear(hidden_dim, samples_per_token * channels)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.size(-1) != self.output.in_features:
            raise ValueError("hidden must have shape [B,S,hidden_dim].")
        chunks = self.output(hidden)
        return chunks.reshape(hidden.size(0), hidden.size(1), self.channels, self.samples_per_token)


class AuroraStructuredDecoder(nn.Module):
    """Predict schema-ordered numeric fields for tables/scientific/time-series data."""

    def __init__(self, *, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        if hidden_dim < 1 or output_dim < 1:
            raise ValueError("hidden_dim and output_dim must be positive.")
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, output_dim))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.size(-1) != self.output[0].normalized_shape[0]:
            raise ValueError("hidden must have shape [B,S,hidden_dim].")
        return self.output(hidden)


class AuroraSpatialDecoder(AuroraStructuredDecoder):
    """Predict normalised coordinate/action feature vectors."""


class AuroraGraphEdgeDecoder(nn.Module):
    """Score ordered candidate node pairs for graph link prediction."""

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")
        self.score = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.hidden_dim = hidden_dim

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if node_features.ndim != 3 or node_features.size(-1) != self.hidden_dim:
            raise ValueError("node_features must have shape [B,N,hidden_dim].")
        if edge_index.ndim != 3 or edge_index.size(0) != node_features.size(0) or edge_index.size(-1) != 2:
            raise ValueError("edge_index must have shape [B,E,2].")
        if edge_index.dtype != torch.long:
            raise ValueError("edge_index must be a torch.long tensor.")
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= node_features.size(1)):
            raise ValueError("edge_index contains a node index outside the node sequence.")
        batch = torch.arange(node_features.size(0), device=node_features.device).unsqueeze(1)
        left = node_features[batch, edge_index[..., 0]]
        right = node_features[batch, edge_index[..., 1]]
        return self.score(torch.cat([left, right], dim=-1)).squeeze(-1)


class AuroraBiologicalSequenceDecoder(nn.Module):
    """Predict biological-alphabet tokens; vocabulary is caller-defined and versioned."""
    def __init__(self, *, hidden_dim: int, vocab_size: int = 32) -> None:
        super().__init__()
        if hidden_dim < 1 or vocab_size < 2:
            raise ValueError("hidden_dim must be positive and biological vocab_size at least 2.")
        self.vocab_size = vocab_size
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.size(-1) != self.output.in_features:
            raise ValueError("hidden must have shape [B,S,hidden_dim].")
        return self.output(hidden)


class AuroraGraphStructureDecoder(nn.Module):
    """Predict node features and pairwise edge logits for a dense graph representation."""
    def __init__(self, *, hidden_dim: int, node_feature_dim: int) -> None:
        super().__init__()
        if hidden_dim < 1 or node_feature_dim < 1:
            raise ValueError("graph decoder dimensions must be positive.")
        self.node_features = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, node_feature_dim))
        self.edge_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scale = hidden_dim ** -0.5

    def forward(self, nodes: torch.Tensor) -> dict[str, torch.Tensor]:
        if nodes.ndim != 3 or nodes.size(-1) != self.edge_query.in_features:
            raise ValueError("nodes must have shape [B,N,hidden_dim].")
        query, key = self.edge_query(nodes), self.edge_key(nodes)
        edge_logits = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        return {"node_features": self.node_features(nodes), "edge_logits": edge_logits}


class AuroraPointCloudDecoder(nn.Module):
    """Predict point coordinates and optional per-point attributes."""
    def __init__(self, *, hidden_dim: int, point_feature_dim: int = 0) -> None:
        super().__init__()
        if hidden_dim < 1 or point_feature_dim < 0:
            raise ValueError("point-cloud decoder dimensions are invalid.")
        self.coordinates = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 3))
        self.attributes = (
            nn.Linear(hidden_dim, point_feature_dim) if point_feature_dim else None
        )

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        if hidden.ndim != 3 or hidden.size(-1) != self.coordinates[0].normalized_shape[0]:
            raise ValueError("hidden must have shape [B,N,hidden_dim].")
        result = {"points": self.coordinates(hidden)}
        if self.attributes is not None:
            result["point_features"] = self.attributes(hidden)
        return result
