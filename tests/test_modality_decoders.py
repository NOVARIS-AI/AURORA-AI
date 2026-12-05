import pytest
import torch

from aurora.modality_decoders import (
    AuroraAudioFrameDecoder,
    AuroraByteDecoder,
    AuroraGraphEdgeDecoder,
    AuroraImagePatchDecoder,
    AuroraSpatialDecoder,
    AuroraStructuredDecoder,
)


def test_byte_image_audio_and_structured_decoders():
    hidden = torch.randn(2, 5, 16, requires_grad=True)
    byte_logits = AuroraByteDecoder(hidden_dim=16)(hidden)
    image = AuroraImagePatchDecoder(hidden_dim=16, patch_size=4)(hidden)
    audio = AuroraAudioFrameDecoder(hidden_dim=16, samples_per_token=20)(hidden)
    structured = AuroraStructuredDecoder(hidden_dim=16, output_dim=7)(hidden)
    spatial = AuroraSpatialDecoder(hidden_dim=16, output_dim=6)(hidden)

    assert byte_logits.shape == (2, 5, 256)
    assert image.shape == (2, 5, 3, 4, 4)
    assert audio.shape == (2, 5, 1, 20)
    assert structured.shape == (2, 5, 7)
    assert spatial.shape == (2, 5, 6)
    (byte_logits.mean() + image.mean() + audio.mean() + structured.mean() + spatial.mean()).backward()
    assert hidden.grad is not None


def test_graph_edge_decoder_scores_candidate_pairs():
    nodes = torch.randn(2, 4, 16, requires_grad=True)
    edges = torch.tensor([[[0, 1], [2, 3]], [[1, 2], [0, 3]]])
    scores = AuroraGraphEdgeDecoder(hidden_dim=16)(nodes, edges)
    assert scores.shape == (2, 2)
    scores.sum().backward()
    assert nodes.grad is not None


def test_decoders_reject_invalid_shapes_and_edges():
    decoder = AuroraGraphEdgeDecoder(hidden_dim=8)
    with pytest.raises(ValueError, match="edge_index"):
        decoder(torch.randn(1, 3, 8), torch.ones(1, 2, 2))
    with pytest.raises(ValueError, match="outside"):
        decoder(torch.randn(1, 3, 8), torch.tensor([[[0, 3]]]))
    with pytest.raises(ValueError, match="hidden"):
        AuroraByteDecoder(hidden_dim=8)(torch.randn(1, 2, 7))
