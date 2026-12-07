"""First trainable modality encoders for AURORA's shared-backbone experiments.

These are small research baselines, not production-quality perception systems.
Inputs are tensors already decoded by trusted dataset adapters. The encoders
preserve sequence structure but do not perform semantic alignment or data governance.
"""
from __future__ import annotations

import torch
from torch import nn

from aurora.multimodal_adapters import EncodedModality, ModalityAdapterError


class ImagePatchEncoder(nn.Module):
    """Patchify images and project patches into the shared hidden dimension."""

    def __init__(self, hidden_size: int, *, in_channels: int = 3, patch_size: int = 16,
                 max_patches: int = 4096) -> None:
        super().__init__()
        if min(hidden_size, in_channels, patch_size, max_patches) < 1:
            raise ValueError("Encoder dimensions must be positive.")
        self.patch_size = patch_size
        self.projection = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size,
                                    stride=patch_size, bias=True)
        self.position = nn.Embedding(max_patches, hidden_size)
        self.max_patches = max_patches

    def forward(self, images: torch.Tensor) -> EncodedModality:
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ModalityAdapterError("Images must have shape [batch, channels, height, width].")
        if not images.is_floating_point() or not torch.isfinite(images).all():
            raise ModalityAdapterError("Images must be finite floating-point tensors.")
        patches = self.projection(images).flatten(2).transpose(1, 2)
        batch, count, _ = patches.shape
        if count < 1 or count > self.max_patches:
            raise ModalityAdapterError(f"Image patch count must be in [1, {self.max_patches}].")
        positions = torch.arange(count, device=images.device)
        embeddings = patches + self.position(positions)[None, :, :]
        return EncodedModality(
            "images_and_diagrams", embeddings,
            torch.ones((batch, count), dtype=torch.bool, device=images.device),
        )


class AudioFrameEncoder(nn.Module):
    """Convert waveform windows into a sequence of learned acoustic frame embeddings."""

    def __init__(self, hidden_size: int, *, in_channels: int = 1,
                 frame_size: int = 400, hop_size: int = 160,
                 max_frames: int = 8192) -> None:
        super().__init__()
        if min(hidden_size, in_channels, frame_size, hop_size, max_frames) < 1:
            raise ValueError("Encoder dimensions must be positive.")
        self.frame_size = frame_size
        self.hop_size = hop_size
        self.projection = nn.Conv1d(in_channels, hidden_size, kernel_size=frame_size,
                                    stride=hop_size, bias=True)
        self.position = nn.Embedding(max_frames, hidden_size)
        self.max_frames = max_frames

    def forward(self, waveform: torch.Tensor, *, sample_rate_hz: int) -> EncodedModality:
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
            raise ModalityAdapterError("Audio must have shape [batch, channels, samples].")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz <= 0:
            raise ModalityAdapterError("sample_rate_hz must be a positive integer.")
        if not waveform.is_floating_point() or not torch.isfinite(waveform).all():
            raise ModalityAdapterError("Audio must be finite floating-point tensors.")
        if waveform.shape[-1] < self.frame_size:
            raise ModalityAdapterError("Audio is shorter than one encoder frame.")
        frames = self.projection(waveform).transpose(1, 2)
        batch, count, _ = frames.shape
        if count > self.max_frames:
            raise ModalityAdapterError(f"Audio frame count exceeds {self.max_frames}.")
        positions = torch.arange(count, device=waveform.device)
        embeddings = frames + self.position(positions)[None, :, :]
        times = (positions.to(torch.float32) * self.hop_size / sample_rate_hz)
        return EncodedModality(
            "audio_and_speech", embeddings,
            torch.ones((batch, count), dtype=torch.bool, device=waveform.device),
            timestamps_seconds=times,
            segment_metadata={"sample_rate_hz": sample_rate_hz, "frame_size": self.frame_size,
                              "hop_size": self.hop_size},
        )


class SensorSequenceEncoder(nn.Module):
    """Project typed numeric sensor/time-series features into shared token embeddings."""

    def __init__(self, feature_count: int, hidden_size: int, *, max_steps: int = 16384) -> None:
        super().__init__()
        if min(feature_count, hidden_size, max_steps) < 1:
            raise ValueError("Encoder dimensions must be positive.")
        self.feature_count = feature_count
        self.projection = nn.Linear(feature_count, hidden_size)
        self.position = nn.Embedding(max_steps, hidden_size)
        self.max_steps = max_steps

    def forward(self, values: torch.Tensor, *, timestamps_seconds: torch.Tensor | None = None,
                units: str | None = None) -> EncodedModality:
        if not isinstance(values, torch.Tensor) or values.ndim != 3:
            raise ModalityAdapterError("Sensor values must have shape [batch, time, features].")
        batch, steps, features = values.shape
        if features != self.feature_count or steps < 1 or steps > self.max_steps:
            raise ModalityAdapterError("Sensor feature count or sequence length is invalid.")
        if not values.is_floating_point() or not torch.isfinite(values).all():
            raise ModalityAdapterError("Sensor values must be finite floating-point tensors.")
        positions = torch.arange(steps, device=values.device)
        embeddings = self.projection(values) + self.position(positions)[None, :, :]
        if timestamps_seconds is not None:
            if timestamps_seconds.shape not in {(steps,), (batch, steps)}:
                raise ModalityAdapterError("Sensor timestamps must have shape [time] or [batch, time].")
            if not timestamps_seconds.is_floating_point() or not torch.isfinite(timestamps_seconds).all():
                raise ModalityAdapterError("Sensor timestamps must be finite floating-point values.")
            if torch.any(timestamps_seconds < 0):
                raise ModalityAdapterError("Sensor timestamps cannot be negative.")
        metadata = {"feature_count": features}
        if units is not None:
            metadata["units"] = units
        return EncodedModality(
            "scientific_and_sensor_data", embeddings,
            torch.ones((batch, steps), dtype=torch.bool, device=values.device),
            timestamps_seconds=timestamps_seconds,
            segment_metadata=metadata,
        )


class VideoFrameEncoder(nn.Module):
    """Encode each video frame as image patches and retain per-patch frame timestamps."""

    def __init__(self, hidden_size: int, *, in_channels: int = 3, patch_size: int = 16,
                 max_patches_per_frame: int = 1024, max_frames: int = 2048) -> None:
        super().__init__()
        self.image_encoder = ImagePatchEncoder(
            hidden_size, in_channels=in_channels, patch_size=patch_size,
            max_patches=max_patches_per_frame,
        )
        self.frame_position = nn.Embedding(max_frames, hidden_size)
        self.max_frames = max_frames

    def forward(self, frames: torch.Tensor, *, timestamps_seconds: torch.Tensor) -> EncodedModality:
        if not isinstance(frames, torch.Tensor) or frames.ndim != 5:
            raise ModalityAdapterError("Video frames must have shape [batch, frames, channels, height, width].")
        batch, frame_count, channels, height, width = frames.shape
        if frame_count < 1 or frame_count > self.max_frames:
            raise ModalityAdapterError(f"Video frame count must be in [1, {self.max_frames}].")
        if timestamps_seconds.shape not in {(frame_count,), (batch, frame_count)}:
            raise ModalityAdapterError("Video timestamps must have shape [frames] or [batch, frames].")
        if not timestamps_seconds.is_floating_point() or not torch.isfinite(timestamps_seconds).all():
            raise ModalityAdapterError("Video timestamps must be finite floating-point values.")
        if torch.any(timestamps_seconds < 0):
            raise ModalityAdapterError("Video timestamps cannot be negative.")
        encoded = self.image_encoder(frames.reshape(batch * frame_count, channels, height, width))
        patch_count = encoded.embeddings.shape[1]
        frame_ids = torch.arange(frame_count, device=frames.device)
        frame_bias = self.frame_position(frame_ids).repeat_interleave(patch_count, dim=0)
        tokens = encoded.embeddings.reshape(batch, frame_count * patch_count, -1)
        tokens = tokens + frame_bias[None, :, :]
        if timestamps_seconds.ndim == 1:
            times = timestamps_seconds.to(device=frames.device).repeat_interleave(patch_count)
        else:
            times = timestamps_seconds.to(device=frames.device).repeat_interleave(patch_count, dim=1)
        return EncodedModality(
            "video_and_temporal_events", tokens,
            torch.ones((batch, frame_count * patch_count), dtype=torch.bool, device=frames.device),
            timestamps_seconds=times,
            segment_metadata={"frame_count": frame_count, "patches_per_frame": patch_count},
        )

class GraphStructureEncoder(nn.Module):
    """Encode batched graphs as node-token sequences using directed message passing.

    Inputs use padded dense adjacency matrices so batches can contain graphs with
    different node counts. adjacency[b, i, j] means an edge from node i to j.
    The encoder keeps node order and graph structure; it does not invent a
    universal serialization for arbitrary graph schemas.
    """

    def __init__(self, node_feature_count: int, hidden_size: int, *,
                 message_layers: int = 2, max_nodes: int = 4096) -> None:
        super().__init__()
        if min(node_feature_count, hidden_size, message_layers, max_nodes) < 1:
            raise ValueError("Graph encoder dimensions must be positive.")
        self.node_feature_count = node_feature_count
        self.hidden_size = hidden_size
        self.max_nodes = max_nodes
        self.input_projection = nn.Linear(node_feature_count, hidden_size)
        self.incoming = nn.ModuleList(
            nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(message_layers)
        )
        self.outgoing = nn.ModuleList(
            nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(message_layers)
        )
        self.updates = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_size * 3, hidden_size * 2),
                nn.GELU(),
                nn.Linear(hidden_size * 2, hidden_size),
            ) for _ in range(message_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(message_layers))

    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor, *,
                node_mask: torch.Tensor | None = None, graph_type: str = "generic",
                node_feature_schema: str | None = None) -> EncodedModality:
        if not isinstance(node_features, torch.Tensor) or node_features.ndim != 3:
            raise ModalityAdapterError("Node features must have shape [batch, nodes, features].")
        batch, nodes, features = node_features.shape
        if nodes < 1 or nodes > self.max_nodes or features != self.node_feature_count:
            raise ModalityAdapterError("Graph node count or feature width is invalid.")
        if not node_features.is_floating_point() or not torch.isfinite(node_features).all():
            raise ModalityAdapterError("Graph node features must be finite floating-point values.")
        if not isinstance(adjacency, torch.Tensor) or tuple(adjacency.shape) != (batch, nodes, nodes):
            raise ModalityAdapterError("Adjacency must have shape [batch, nodes, nodes].")
        if adjacency.dtype == torch.bool:
            edge_mask = adjacency
        elif adjacency.is_floating_point() or adjacency.dtype in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
        ):
            if not torch.isfinite(adjacency).all():
                raise ModalityAdapterError("Adjacency must be finite.")
            if torch.any(adjacency < 0):
                raise ModalityAdapterError("Adjacency weights cannot be negative.")
            edge_mask = adjacency != 0
        else:
            raise ModalityAdapterError("Adjacency must be boolean or numeric.")
        if node_mask is None:
            node_mask = torch.ones((batch, nodes), dtype=torch.bool, device=node_features.device)
        if not isinstance(node_mask, torch.Tensor) or tuple(node_mask.shape) != (batch, nodes):
            raise ModalityAdapterError("node_mask must have shape [batch, nodes].")
        if not torch.all((node_mask == 0) | (node_mask == 1)):
            raise ModalityAdapterError("node_mask values must be binary.")
        node_mask = node_mask.to(device=node_features.device, dtype=torch.bool)
        edge_mask = edge_mask.to(device=node_features.device)
        if torch.any(edge_mask & ~(node_mask[:, :, None] & node_mask[:, None, :])):
            raise ModalityAdapterError("Edges cannot reference padded or masked nodes.")

        weights = adjacency.to(device=node_features.device, dtype=node_features.dtype)
        weights = weights * (node_mask[:, :, None] & node_mask[:, None, :]).to(weights.dtype)
        outgoing_degree = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        incoming_degree = weights.sum(dim=-2).unsqueeze(-1).clamp_min(1.0)
        h = self.input_projection(node_features)
        for in_layer, out_layer, update, norm in zip(
            self.incoming, self.outgoing, self.updates, self.norms
        ):
            outgoing_messages = torch.bmm(weights, h) / outgoing_degree
            incoming_messages = torch.bmm(weights.transpose(1, 2), h) / incoming_degree
            delta = update(torch.cat((h, out_layer(outgoing_messages),
                                      in_layer(incoming_messages)), dim=-1))
            h = norm(h + delta)
            h = h * node_mask.unsqueeze(-1).to(h.dtype)

        edge_counts = edge_mask.sum(dim=(1, 2)).tolist()
        metadata = {
            "graph_type": graph_type,
            "directed_adjacency": True,
            "node_counts": node_mask.sum(dim=1).tolist(),
            "edge_counts": [int(value) for value in edge_counts],
        }
        if node_feature_schema is not None:
            metadata["node_feature_schema"] = node_feature_schema
        encoded = EncodedModality(
            "graphs_and_networks", h, node_mask, segment_metadata=metadata
        )
        encoded.validate(expected_hidden_size=self.hidden_size)
        return encoded


class PointCloud3DEncoder(nn.Module):
    """Encode 3D point clouds as geometry-aware point-token sequences.

    Coordinates are retained in the caller's declared frame and units. The
    encoder does not silently normalize away physical scale or coordinate
    meaning; optional point attributes are projected alongside xyz geometry.
    """

    def __init__(self, hidden_size: int, *, point_feature_count: int = 0,
                 max_points: int = 65536, fourier_bands: int = 4) -> None:
        super().__init__()
        if min(hidden_size, max_points, fourier_bands) < 1 or point_feature_count < 0:
            raise ValueError("3D encoder dimensions are invalid.")
        self.hidden_size = hidden_size
        self.point_feature_count = point_feature_count
        self.max_points = max_points
        self.fourier_bands = fourier_bands
        geometry_width = 3 * (1 + 2 * fourier_bands)
        self.projection = nn.Sequential(
            nn.Linear(geometry_width + point_feature_count, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, points: torch.Tensor, *, point_features: torch.Tensor | None = None,
                point_mask: torch.Tensor | None = None, coordinate_frame: str,
                coordinate_units: str) -> EncodedModality:
        if not isinstance(points, torch.Tensor) or points.ndim != 3 or points.shape[-1] != 3:
            raise ModalityAdapterError("3D points must have shape [batch, points, 3].")
        batch, count, _ = points.shape
        if count < 1 or count > self.max_points:
            raise ModalityAdapterError(f"Point count must be in [1, {self.max_points}].")
        if not points.is_floating_point() or not torch.isfinite(points).all():
            raise ModalityAdapterError("3D coordinates must be finite floating-point values.")
        if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
            raise ModalityAdapterError("coordinate_frame must be declared.")
        if not isinstance(coordinate_units, str) or not coordinate_units.strip():
            raise ModalityAdapterError("coordinate_units must be declared.")

        if point_features is None:
            if self.point_feature_count:
                raise ModalityAdapterError("This encoder configuration requires point_features.")
            point_features = points.new_zeros((batch, count, 0))
        if not isinstance(point_features, torch.Tensor) or tuple(point_features.shape) != (
            batch, count, self.point_feature_count
        ):
            raise ModalityAdapterError(
                f"point_features must have shape [batch, points, {self.point_feature_count}]."
            )
        if not point_features.is_floating_point() or not torch.isfinite(point_features).all():
            raise ModalityAdapterError("Point attributes must be finite floating-point values.")

        if point_mask is None:
            point_mask = torch.ones((batch, count), dtype=torch.bool, device=points.device)
        if not isinstance(point_mask, torch.Tensor) or tuple(point_mask.shape) != (batch, count):
            raise ModalityAdapterError("point_mask must have shape [batch, points].")
        if not torch.all((point_mask == 0) | (point_mask == 1)):
            raise ModalityAdapterError("point_mask values must be binary.")
        point_mask = point_mask.to(device=points.device, dtype=torch.bool)

        frequencies = (2.0 ** torch.arange(
            self.fourier_bands, device=points.device, dtype=points.dtype
        )) * torch.pi
        phase = points.unsqueeze(-1) * frequencies
        geometry = torch.cat(
            (points, torch.sin(phase).flatten(-2), torch.cos(phase).flatten(-2)), dim=-1
        )
        embeddings = self.projection(torch.cat(
            (geometry, point_features.to(points.dtype)), dim=-1
        ))
        embeddings = embeddings * point_mask.unsqueeze(-1).to(embeddings.dtype)
        encoded = EncodedModality(
            "3d_geometry_and_point_clouds", embeddings, point_mask,
            segment_metadata={
                "coordinate_frame": coordinate_frame,
                "coordinate_units": coordinate_units,
                "point_counts": point_mask.sum(dim=1).tolist(),
                "fourier_bands": self.fourier_bands,
                "scale_preserved": True,
            },
        )
        encoded.validate(expected_hidden_size=self.hidden_size)
        return encoded

