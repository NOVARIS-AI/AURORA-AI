import pytest
import torch

from aurora.modality_encoders import (
    AuroraAudioEncoder,
    AuroraGraphEncoder,
    AuroraSpatialEncoder,
    AuroraStructuredEncoder,
    AuroraSymbolicEncoder,
    AuroraVideoEncoder,
)


def test_audio_encoder_handles_mono_and_stereo():
    encoder = AuroraAudioEncoder(embed_dim=16, hop_size=8)
    assert encoder(torch.randn(2, 64)).shape == (2, 8, 16)
    assert encoder(torch.randn(2, 2, 64)).shape == (2, 8, 16)


def test_video_encoder_creates_temporal_tokens():
    encoder = AuroraVideoEncoder(image_size=32, patch_size=8, embed_dim=16, n_heads=4)
    frames = torch.rand(2, 3, 3, 32, 32)
    assert encoder(frames).shape == (2, 3, 16)


def test_structured_encoder_for_tables_science_and_time_series():
    encoder = AuroraStructuredEncoder(input_dim=5, embed_dim=16)
    assert encoder(torch.randn(2, 7, 5)).shape == (2, 7, 16)


def test_symbolic_encoder_handles_byte_sequences():
    encoder = AuroraSymbolicEncoder(embed_dim=16)
    assert encoder(torch.randint(0, 256, (2, 12))).shape == (2, 12, 16)


def test_spatial_encoder_adds_typed_coordinate_embeddings():
    encoder = AuroraSpatialEncoder(coordinate_feature_dim=6, embed_dim=16)
    coordinates = torch.randn(2, 5, 6)
    kinds = torch.randint(0, 32, (2, 5))
    assert encoder(coordinates, kinds).shape == (2, 5, 16)


def test_graph_encoder_accepts_node_features_and_adjacency():
    encoder = AuroraGraphEncoder(node_feature_dim=4, embed_dim=16, n_heads=4)
    nodes = torch.randn(2, 3, 4)
    adjacency = torch.zeros(2, 3, 3, dtype=torch.bool)
    assert encoder(nodes, adjacency_mask=adjacency).shape == (2, 3, 16)


def test_invalid_audio_and_symbolic_inputs_rejected():
    with pytest.raises(ValueError, match="waveform"):
        AuroraAudioEncoder(embed_dim=16, hop_size=8)(torch.randn(2, 3, 20))
    with pytest.raises(ValueError, match="range"):
        AuroraSymbolicEncoder(embed_dim=16)(torch.full((1, 2), 300, dtype=torch.long))
