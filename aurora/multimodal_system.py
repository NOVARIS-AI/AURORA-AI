"""Composable AURORA multimodal system: encoders -> shared core -> output heads.

This is a trainable research architecture. It accepts tensors that have already
been safely decoded and normalised; it does not itself decode arbitrary files.
"""
from __future__ import annotations

from collections.abc import Mapping

import math

import torch
from torch import nn

from aurora.config import ModelConfig
from aurora.multimodal_generation import GeneratedModality, GenerationError
from aurora.modality_decoders import (
    AuroraAudioFrameDecoder,
    AuroraBiologicalSequenceDecoder,
    AuroraByteDecoder,
    AuroraGraphEdgeDecoder,
    AuroraGraphStructureDecoder,
    AuroraImagePatchDecoder,
    AuroraPointCloudDecoder,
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
        biological_vocab_size: int = 32,
        point_feature_dim: int = 0,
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
        self.symbolic_encoder = AuroraSymbolicEncoder(embed_dim=width, vocab_size=config.vocab_size)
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
        self.byte_decoder = AuroraByteDecoder(hidden_dim=width, vocab_size=config.vocab_size)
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
        self.graph_structure_decoder = AuroraGraphStructureDecoder(
            hidden_dim=width, node_feature_dim=graph_node_feature_dim
        )
        self.point_cloud_decoder = AuroraPointCloudDecoder(
            hidden_dim=width, point_feature_dim=point_feature_dim
        )
        self.biological_sequence_decoder = AuroraBiologicalSequenceDecoder(
            hidden_dim=width, vocab_size=biological_vocab_size
        )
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
        if modality == "biological_sequences":
            result["logits"] = self.biological_sequence_decoder(hidden)
        elif modality in self.SYMBOLIC or modality == "text" or (modality == "music" and "token_ids" in inputs):
            result["logits"] = self.byte_decoder(hidden)
        elif modality == "images":
            result["reconstruction"] = self.image_decoder(hidden[:, 1:, :])
        elif modality in self.AUDIO:
            result["reconstruction"] = self.audio_decoder(hidden)
        elif modality in self.STRUCTURED:
            result["reconstruction"] = self.structured_decoders[modality](hidden)
        elif modality == "3d_geometry":
            result["point_cloud"] = self.point_cloud_decoder(hidden)
        elif modality in self.SPATIAL:
            result["reconstruction"] = self.spatial_decoders[modality](hidden)
        elif modality == "graphs_knowledge":
            graph_output = self.graph_structure_decoder(hidden)
            result["node_feature_predictions"] = graph_output["node_features"]
            result["adjacency_logits"] = graph_output["edge_logits"]
            if "edge_index" in inputs:
                result["edge_logits"] = self.graph_edge_decoder(hidden, inputs["edge_index"])
        elif modality == "video":
            result["temporal_order_logits"] = self.video_order_decoder(hidden.mean(dim=1))
        return result

    def text_logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.backbone.text_logits(hidden)


    @torch.no_grad()
    def generate_text_tokens(
        self,
        prompt_token_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample byte-token IDs from the shared text pathway.

        This is a decoding algorithm, not a claim of useful language ability:
        model weights must be trained and evaluated before generated text is
        meaningful. No EOS token is reserved in the byte vocabulary.
        """
        if (not isinstance(prompt_token_ids, torch.Tensor)
                or prompt_token_ids.ndim != 2
                or prompt_token_ids.dtype != torch.long
                or prompt_token_ids.size(0) < 1
                or prompt_token_ids.size(1) < 1):
            raise GenerationError("prompt_token_ids must be non-empty [B,S] torch.long.")
        if prompt_token_ids.min() < 0 or prompt_token_ids.max() >= self.config.vocab_size:
            raise GenerationError("Prompt token IDs are outside the configured vocabulary.")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise GenerationError("max_new_tokens must be a non-negative integer.")
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
            raise GenerationError("temperature must be finite and non-negative.")
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int)
                                  or top_k < 1 or top_k > self.config.vocab_size):
            raise GenerationError("top_k must be between 1 and vocab_size.")
        if max_new_tokens > self.config.block_size:
            raise GenerationError("max_new_tokens cannot exceed block_size.")
        generated = prompt_token_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.block_size:]
            output = self("text", {"token_ids": context}, causal=True)
            logits = output["logits"][:, -1, :]
            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / float(temperature)
                if top_k is not None:
                    threshold = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))
                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_token), dim=1)
        return generated

    @torch.no_grad()
    def generate_from_hidden(
        self,
        modality: str,
        hidden_states: torch.Tensor,
        *,
        metadata: Mapping[str, object] | None = None,
    ) -> GeneratedModality:
        """Decode shared hidden sequences into typed modality-native tensors.

        Image/audio/video outputs are tensors in model-native patch/chunk form;
        codecs and serialization remain separate, explicitly configured stages.
        """
        meta = dict(metadata or {})
        request = GeneratedModality
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
            raise GenerationError("hidden_states must have shape [B,S,d_model].")
        if hidden_states.size(0) < 1 or hidden_states.size(1) < 1:
            raise GenerationError("hidden_states batch and sequence must be non-empty.")
        if hidden_states.size(-1) != self.config.d_model:
            raise GenerationError("hidden_states width must equal config.d_model.")
        if not hidden_states.is_floating_point() or not torch.isfinite(hidden_states).all():
            raise GenerationError("hidden_states must be finite floating-point values.")

        if modality == "biological_sequences":
            logits = self.biological_sequence_decoder(hidden_states)
            tokens = logits.argmax(dim=-1)
            return request(modality, {"token_ids": tokens, "logits": logits},
                           {"operation": "parallel_biological_token_prediction",
                            "vocab_size": self.biological_sequence_decoder.vocab_size,
                            "alphabet": meta.get("alphabet", "caller_defined"), **meta})
        if modality in {"text", "code", "documents", "mathematics", "tool_traces"}:
            logits = self.byte_decoder(hidden_states)
            tokens = logits.argmax(dim=-1)
            return request(modality, {"token_ids": tokens, "logits": logits},
                           {"operation": "parallel_token_prediction", "autoregressive": False})
        if modality == "images":
            patches = self.image_decoder(hidden_states)
            return request(modality, {"patches": patches},
                           {"layout": "B,S,C,P,P", "patch_size": self.image_decoder.patch_size,
                            "channels": self.image_decoder.channels, **meta})
        if modality in {"audio", "speech", "music"}:
            chunks = self.audio_decoder(hidden_states)
            waveform = chunks.permute(0, 2, 1, 3).reshape(
                chunks.size(0), chunks.size(2), -1
            )
            return request(modality, {"waveform_chunks": chunks, "waveform": waveform},
                           {"layout": "B,C,S*samples_per_token",
                            "samples_per_token": self.audio_decoder.samples_per_token, **meta})
        if modality == "video":
            patches = self.image_decoder(hidden_states)
            return request(modality, {"frame_patches": patches},
                           {"layout": "B,T,patches,C,P,P",
                            "patch_size": self.image_decoder.patch_size,
                            "note": "Each hidden token is interpreted as one frame patch; spatial patch-grid assembly is external.",
                            **meta})
        if modality == "graphs_knowledge":
            graph = self.graph_structure_decoder(hidden_states)
            threshold = meta.get("edge_threshold", 0.0)
            if not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
                raise GenerationError("edge_threshold must be finite.")
            adjacency = graph["edge_logits"] >= float(threshold)
            if not meta.get("allow_self_loops", False):
                diagonal = torch.eye(adjacency.size(-1), device=adjacency.device, dtype=torch.bool)
                adjacency = adjacency & ~diagonal.unsqueeze(0)
            return request(modality, {**graph, "adjacency": adjacency},
                           {"representation": "dense_directed_graph", **meta})
        if modality == "3d_geometry":
            geometry = self.point_cloud_decoder(hidden_states)
            frame = meta.get("coordinate_frame")
            units = meta.get("coordinate_units")
            if not isinstance(frame, str) or not frame.strip() or not isinstance(units, str) or not units.strip():
                raise GenerationError("3D geometry output requires coordinate_frame and coordinate_units metadata.")
            return request(modality, geometry,
                           {"coordinate_frame": frame, "coordinate_units": units, **meta})
        if modality in self.structured_decoders:
            values = self.structured_decoders[modality](hidden_states)
            return request(modality, {"values": values},
                           {"feature_count": values.size(-1), **meta})
        if modality in self.spatial_decoders:
            coordinates = self.spatial_decoders[modality](hidden_states)
            return request(modality, {"coordinates_or_actions": coordinates},
                           {"feature_count": coordinates.size(-1), **meta})
        raise GenerationError(
            f"No native output head is configured for {modality!r}; graph topology, "
            "3D geometry, and additional modalities need dedicated decoders."
        )
