"""Built-in bridges from decoded modality payloads to AURORA's shared token contract.

These adapters do not fetch or decode files. Callers must pass trusted, validated
tensors from the rights-gated data pipeline. Every adapter returns the same
EncodedModality contract so the registry can route open-world modalities.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from aurora.multimodal_adapters import (
    EncodedModality,
    ModalityAdapterError,
    ModalityInput,
    ModalityAdapterRegistry,
)
from aurora.multimodal_encoders import (
    AudioFrameEncoder,
    GraphStructureEncoder,
    ImagePatchEncoder,
    PointCloud3DEncoder,
    SensorSequenceEncoder,
    VideoFrameEncoder,
)


def _mapping(item: ModalityInput) -> dict[str, Any]:
    if not isinstance(item.payload, dict):
        raise ModalityAdapterError(f"{item.modality} payload must be a tensor mapping.")
    return item.payload


class ImageAdapter(nn.Module):
    modality = "images_and_diagrams"

    def __init__(self, hidden_size: int, *, patch_size: int = 16) -> None:
        super().__init__()
        self.encoder = ImagePatchEncoder(hidden_size, patch_size=patch_size)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.encoder.projection.out_channels:
            raise ModalityAdapterError("Image adapter hidden size differs from its configured encoder.")
        return self.encoder(_mapping(item)["images"])


class AudioAdapter(nn.Module):
    modality = "audio_and_speech"

    def __init__(self, hidden_size: int, *, frame_size: int = 400, hop_size: int = 160) -> None:
        super().__init__()
        self.encoder = AudioFrameEncoder(hidden_size, frame_size=frame_size, hop_size=hop_size)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.encoder.projection.out_channels:
            raise ModalityAdapterError("Audio adapter hidden size differs from its configured encoder.")
        data = _mapping(item)
        encoded = self.encoder(data["waveform"], sample_rate_hz=data["sample_rate_hz"])
        encoded.modality = item.modality
        return encoded


class VideoAdapter(nn.Module):
    modality = "video_and_temporal_events"

    def __init__(self, hidden_size: int, *, patch_size: int = 16) -> None:
        super().__init__()
        self.encoder = VideoFrameEncoder(hidden_size, patch_size=patch_size)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.encoder.image_encoder.projection.out_channels:
            raise ModalityAdapterError("Video adapter hidden size differs from its configured encoder.")
        data = _mapping(item)
        return self.encoder(data["frames"], timestamps_seconds=data["timestamps_seconds"])


class SensorAdapter(nn.Module):
    modality = "scientific_and_sensor_data"

    def __init__(self, feature_count: int, hidden_size: int) -> None:
        super().__init__()
        self.encoder = SensorSequenceEncoder(feature_count, hidden_size)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.encoder.projection.out_features:
            raise ModalityAdapterError("Sensor adapter hidden size differs from its configured encoder.")
        data = _mapping(item)
        return self.encoder(data["values"], timestamps_seconds=data.get("timestamps_seconds"),
                            units=data.get("units"))


class GeospatialAdapter(SensorAdapter):
    modality = "geospatial"

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        encoded = super().encode(item, hidden_size=hidden_size)
        encoded.modality = item.modality
        encoded.segment_metadata["coordinate_reference_system"] = item.metadata.get(
            "coordinate_reference_system", "unspecified"
        )
        encoded.segment_metadata["coordinate_units"] = item.metadata.get("coordinate_units", "unspecified")
        return encoded


class GraphAdapter(nn.Module):
    modality = "graphs_and_networks"

    def __init__(self, node_feature_count: int, hidden_size: int) -> None:
        super().__init__()
        self.encoder = GraphStructureEncoder(node_feature_count, hidden_size)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.encoder.hidden_size:
            raise ModalityAdapterError("Graph adapter hidden size differs from its configured encoder.")
        data = _mapping(item)
        return self.encoder(data["node_features"], data["adjacency"], node_mask=data.get("node_mask"),
                            graph_type=str(item.metadata.get("graph_type", "generic")),
                            node_feature_schema=item.metadata.get("node_feature_schema"))


class PointCloudAdapter(nn.Module):
    modality = "3d_geometry_and_point_clouds"

    def __init__(self, hidden_size: int, *, point_feature_count: int = 0) -> None:
        super().__init__()
        self.encoder = PointCloud3DEncoder(hidden_size, point_feature_count=point_feature_count)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.encoder.hidden_size:
            raise ModalityAdapterError("3D adapter hidden size differs from its configured encoder.")
        data = _mapping(item)
        return self.encoder(data["points"], point_features=data.get("point_features"),
                            point_mask=data.get("point_mask"),
                            coordinate_frame=str(item.metadata.get("coordinate_frame", "")),
                            coordinate_units=str(item.metadata.get("coordinate_units", "")))


class BiologicalSequenceAdapter(nn.Module):
    """Simple token embedding bridge; biological tokenization remains caller-owned."""

    modality = "biological_sequences"

    def __init__(self, vocab_size: int, hidden_size: int, *, max_length: int = 16384) -> None:
        super().__init__()
        if min(vocab_size, hidden_size, max_length) < 1:
            raise ValueError("Biological sequence adapter dimensions must be positive.")
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_length, hidden_size)

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if hidden_size != self.hidden_size:
            raise ModalityAdapterError("Biological adapter hidden size differs from its configuration.")
        data = _mapping(item)
        tokens = data.get("token_ids")
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.dtype != torch.long:
            raise ModalityAdapterError("Biological token_ids must be a [batch, sequence] long tensor.")
        batch, length = tokens.shape
        if length < 1 or length > self.max_length:
            raise ModalityAdapterError("Biological sequence length is outside configured bounds.")
        if torch.any(tokens < 0) or torch.any(tokens >= self.token_embedding.num_embeddings):
            raise ModalityAdapterError("Biological token ID is outside the configured vocabulary.")
        positions = torch.arange(length, device=tokens.device)
        embeddings = self.token_embedding(tokens) + self.position_embedding(positions)[None, :, :]
        mask = data.get("attention_mask", torch.ones((batch, length), dtype=torch.bool, device=tokens.device))
        encoded = EncodedModality(item.modality, embeddings, mask,
                                  segment_metadata={"tokenizer": item.metadata.get("tokenizer", "caller_defined")})
        encoded.validate(expected_hidden_size=hidden_size)
        return encoded


def register_builtin_adapters(
    registry: ModalityAdapterRegistry,
    *,
    hidden_size: int,
    sensor_feature_count: int,
    graph_node_feature_count: int,
    biological_vocab_size: int,
    point_feature_count: int = 0,
    replace: bool = False,
) -> ModalityAdapterRegistry:
    """Register core modality lanes with explicit dataset feature dimensions."""
    adapters = (
        ImageAdapter(hidden_size),
        AudioAdapter(hidden_size),
        VideoAdapter(hidden_size),
        SensorAdapter(sensor_feature_count, hidden_size),
        GeospatialAdapter(sensor_feature_count, hidden_size),
        GraphAdapter(graph_node_feature_count, hidden_size),
        PointCloudAdapter(hidden_size, point_feature_count=point_feature_count),
        BiologicalSequenceAdapter(biological_vocab_size, hidden_size),
    )
    for adapter in adapters:
        registry.register(adapter, replace=replace)
    return registry
