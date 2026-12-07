import pytest
import torch

from aurora.config import ModelConfig
from aurora.multimodal_generation import GenerationError
from aurora.multimodal_system import AuroraMultimodalSystem


@pytest.fixture
def system():
    return AuroraMultimodalSystem(
        ModelConfig(block_size=16, d_model=16, n_heads=4, n_layers=1, dropout=0.0),
        structured_input_dims={"tables": 3},
        spatial_input_dims={"spatial_motion": 4},
        graph_node_feature_dim=5,
        biological_vocab_size=24,
        vision_image_size=16,
        vision_patch_size=8,
    )


def test_biological_generation_uses_its_own_alphabet_head(system):
    output = system.generate_from_hidden(
        "biological_sequences", torch.randn(2, 6, 16), metadata={"alphabet": "amino-acid-v1"}
    )
    assert output.payload["logits"].shape == (2, 6, 24)
    assert output.metadata["vocab_size"] == 24
    assert output.metadata["alphabet"] == "amino-acid-v1"


def test_graph_generation_emits_node_features_and_adjacency(system):
    output = system.generate_from_hidden("graphs_knowledge", torch.randn(2, 5, 16))
    assert output.payload["node_features"].shape == (2, 5, 5)
    assert output.payload["edge_logits"].shape == (2, 5, 5)
    assert output.payload["adjacency"].shape == (2, 5, 5)
    assert torch.diagonal(output.payload["adjacency"], dim1=-2, dim2=-1).sum() == 0


def test_point_cloud_generation_requires_coordinate_semantics(system):
    hidden = torch.randn(1, 8, 16)
    with pytest.raises(GenerationError, match="coordinate_frame"):
        system.generate_from_hidden("3d_geometry", hidden)
    output = system.generate_from_hidden(
        "3d_geometry", hidden,
        metadata={"coordinate_frame": "world", "coordinate_units": "metres"},
    )
    assert output.payload["points"].shape == (1, 8, 3)
    assert output.metadata["coordinate_units"] == "metres"


def test_unknown_native_decoder_is_not_silently_approximated(system):
    with pytest.raises(GenerationError, match="No native output head"):
        system.generate_from_hidden("molecular_structures", torch.randn(1, 3, 16))
