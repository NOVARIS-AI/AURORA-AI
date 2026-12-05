"""Composable AURORA multimodal system: encoders -> shared core -> output heads.

This is a trainable research architecture. It accepts tensors that have already
been safely decoded and normalised; it does not itself decode arbitrary files.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from aurora.config import ModelConfig
from aurora.modality_decoders import (
    AuroraAudioFrameDecoder,
    AuroraByteDecoder,
    AuroraGraphEdgeDecoder,
    AuroraImagePatchDecoder,
    AuroraSpatialDecoder,
    AuroraStructuredDecoder,
)
from aurora.modality_encoders import (
    AuroraAudioEncoder,
    AuroraGraphEncoder,
    AuroraSpatialEncoder,
    AuroraStructuredEncoder,
    AuroraSymbolicEncoder,
    AuroraVideoEncoder,
)
from aurora.multimodal_model import AuroraMultimodalBackbone
from aurora.vision import AuroraVisionEncoder


class AuroraMultimodalSystem(nn.Module):
    """One shared Transformer with modality-specific input and output pathways."""

    SYMBOLIC = {"documents", "code", "mathematics", "biological_sequences", "tool_traces"}
    AUDIO = {"audio", "speech", "music"}
    STRUCTURED = {"tables", "scientific_data", "sensor_timeseries", "geospatial"}
    SPATIAL = {"3d_geometry", "spatial_motion", "robotics_actions"}

    def __init__(
        self,
        config: ModelConfig,
        *,
        structured_input_dims: Mapping[str, int],
        spatial_input_dims: Mapping[str, int],
        graph_node_feature_dim: int,
        audio_embed_dim: int | None = None,
        vision_image_size: int = 128,
        vision_patch_size: int = 16,
    ) -> None:
        super().__init__()
        if not structured_input_dims or not spatial_input_dims:
            raise ValueError("Provide explicit feature dimensions for structured and spatial modalities.")
        if graph_node_feature_dim < 1:
            raise ValueError("graph_node_feature_dim must be positive.")
        width = config.d_model
        audio_width = audio_embed_dim or width
        if audio_width != width:
            raise ValueError("audio_embed_dim must equal config.d_model for the shared encoder interface.")

        input_dims = {
            "images": width,
            "audio": width,
            "video": width,
            "symbolic": width,
            "structured": width,
            "spatial": width,
            "graphs": width,
        }
        self.backbone = AuroraMultimodalBackbone(config, input_dims)
        self.config = config
        self.vision_encoder = AuroraVisionEncoder(
            image_size=vision_image_size,
            patch_size=vision_patch_size,
            embed_dim=width,
        )
        self.audio_encoder = AuroraAudioEncoder(embed_dim=width)
        self.video_encoder = AuroraVideoEncoder(
            image_size=vision_image_size,
            patch_size=vision_patch_size,
            embed_dim=width,
            n_heads=config.n_heads,
        )
        self.symbolic_encoder = AuroraSymbolicEncoder(embed_dim=width)
        self.structured_encoders = nn.ModuleDict({
            name: AuroraStructuredEncoder(input_dim=dim, embed_dim=width)
            for name, dim in structured_input_dims.items()
        })
        self.spatial_encoders = nn.ModuleDict({
            name: AuroraSpatialEncoder(coordinate_feature_dim=dim, embed_dim=width)
            for name, dim in spatial_input_dims.items()
        })
        self.graph_encoder = AuroraGraphEncoder(
            node_feature_dim=graph_node_feature_dim,
            embed_dim=width,
            n_heads=config.n_heads,
        )
        self.byte_decoder = AuroraByteDecoder(hidden_dim=width)
        self.image_decoder = AuroraImagePatchDecoder(hidden_dim=width, patch_size=vision_patch_size)
        self.audio_decoder = AuroraAudioFrameDecoder(hidden_dim=width)
        self.structured_decoders = nn.ModuleDict({
            name: AuroraStructuredDecoder(hidden_dim=width, output_dim=dim)
            for name, dim in structured_input_dims.items()
        })
        self.spatial_decoders = nn.ModuleDict({
            name: AuroraSpatialDecoder(hidden_dim=width, output_dim=dim)
            for name, dim in spatial_input_dims.items()
        })
        self.graph_edge_decoder = AuroraGraphEdgeDecoder(hidden_dim=width)
        self.video_order_decoder = nn.Linear(width, 4)

    def _encode(self, modality: str, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if modality == "images":
            encoded = self.vision_encoder(inputs["pixels"], patch_mask=inputs.get("patch_mask"))
            return encoded
        if modality == "music" and "token_ids" in inputs:
            return self.symbolic_encoder(inputs["token_ids"])
        if modality in self.AUDIO:
            return self.audio_encoder(inputs["waveform"])
        if modality == "video":
            return self.video_encoder(inputs["frames"])
        if modality in self.SYMBOLIC or modality == "text":
            return self.symbolic_encoder(inputs["token_ids"])
        if modality in self.STRUCTURED:
            if modality not in self.structured_encoders:
                raise ValueError(f"No structured feature schema configured for {modality}.")
            return self.structured_encoders[modality](inputs["values"])
        if modality in self.SPATIAL:
            if modality not in self.spatial_encoders:
                raise ValueError(f"No spatial feature schema configured for {modality}.")
            return self.spatial_encoders[modality](inputs["coordinates"], inputs["kind_ids"])
        if modality == "graphs_knowledge":
            return self.graph_encoder(inputs["node_features"], adjacency_mask=inputs.get("adjacency_mask"))
        raise ValueError(f"Unsupported modality: {modality}")

    def forward(
        self,
        modality: str,
        inputs: Mapping[str, torch.Tensor],
        *,
        attention_mask: torch.Tensor | None = None,
        causal: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Encode one modality batch, fuse it, and return shared and task-head outputs."""
        features = self._encode(modality, inputs)
        projector_name = (
            "images" if modality == "images"
            else "symbolic" if modality == "music" and "token_ids" in inputs
            else "audio" if modality in self.AUDIO
            else "video" if modality == "video"
            else "symbolic" if modality in self.SYMBOLIC or modality == "text"
            else "structured" if modality in self.STRUCTURED
            else "spatial" if modality in self.SPATIAL
            else "graphs"
        )
        hidden = self.backbone.forward_embeds(
            self.backbone.embed_modality(projector_name, features),
            attention_mask=attention_mask,
            causal=causal,
        )
        result = {"features": features, "hidden": hidden}
        if modality in self.SYMBOLIC or modality == "text" or (modality == "music" and "token_ids" in inputs):
            result["logits"] = self.byte_decoder(hidden)
        elif modality == "images":
            result["reconstruction"] = self.image_decoder(hidden[:, 1:, :])
        elif modality in self.AUDIO:
            result["reconstruction"] = self.audio_decoder(hidden)
        elif modality in self.STRUCTURED:
            result["reconstruction"] = self.structured_decoders[modality](hidden)
        elif modality in self.SPATIAL:
            result["reconstruction"] = self.spatial_decoders[modality](hidden)
        elif modality == "graphs_knowledge":
            if "edge_index" in inputs:
                result["edge_logits"] = self.graph_edge_decoder(hidden, inputs["edge_index"])
        elif modality == "video":
            result["temporal_order_logits"] = self.video_order_decoder(hidden.mean(dim=1))
        return result

    def text_logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.backbone.text_logits(hidden)
