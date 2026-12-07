import torch

from aurora.modality_decoders import (
    AuroraBiologicalSequenceDecoder,
    AuroraGraphStructureDecoder,
    AuroraPointCloudDecoder,
)


def test_biological_sequence_decoder_predicts_configured_alphabet():
    hidden = torch.randn(2, 7, 16, requires_grad=True)
    decoder = AuroraBiologicalSequenceDecoder(hidden_dim=16, vocab_size=24)
    logits = decoder(hidden)
    assert logits.shape == (2, 7, 24)
    logits.mean().backward()
    assert hidden.grad is not None


def test_graph_structure_decoder_predicts_nodes_and_pairwise_edges():
    hidden = torch.randn(2, 5, 16, requires_grad=True)
    output = AuroraGraphStructureDecoder(hidden_dim=16, node_feature_dim=6)(hidden)
    assert output["node_features"].shape == (2, 5, 6)
    assert output["edge_logits"].shape == (2, 5, 5)
    output["edge_logits"].mean().backward()
    assert hidden.grad is not None


def test_point_cloud_decoder_predicts_xyz_and_optional_attributes():
    hidden = torch.randn(2, 9, 16, requires_grad=True)
    output = AuroraPointCloudDecoder(hidden_dim=16, point_feature_dim=4)(hidden)
    assert output["points"].shape == (2, 9, 3)
    assert output["point_features"].shape == (2, 9, 4)
    output["points"].mean().backward()
    assert hidden.grad is not None
