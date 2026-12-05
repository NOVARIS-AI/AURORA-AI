import pytest
import torch

from aurora.config import ModelConfig
from aurora.multimodal_system import AuroraMultimodalSystem


@pytest.fixture
def system():
    return AuroraMultimodalSystem(
        ModelConfig(block_size=32, d_model=16, n_heads=4, n_layers=1, dropout=0.0),
        structured_input_dims={"tables": 3, "scientific_data": 2},
        spatial_input_dims={"spatial_motion": 4},
        graph_node_feature_dim=5,
        vision_image_size=16,
        vision_patch_size=8,
    )


def test_symbolic_path_runs_through_shared_core_and_byte_head(system):
    tokens = torch.randint(0, 256, (2, 8))
    output = system("code", {"token_ids": tokens})
    assert output["features"].shape == (2, 8, 16)
    assert output["hidden"].shape == (2, 8, 16)
    assert output["logits"].shape == (2, 8, 256)
    output["logits"].mean().backward()
    assert system.symbolic_encoder.embedding.weight.grad is not None


def test_image_audio_and_video_paths_reach_output_heads(system):
    image = system("images", {"pixels": torch.randn(2, 3, 16, 16), "patch_mask": torch.tensor([[True, False, False, False], [False, True, False, False]])})
    audio = system("audio", {"waveform": torch.randn(2, 640)})
    video = system("video", {"frames": torch.randn(2, 3, 3, 16, 16)})
    assert image["reconstruction"].shape == (2, 4, 3, 8, 8)
    assert audio["reconstruction"].shape[0] == 2
    assert video["temporal_order_logits"].shape == (2, 4)


def test_structured_spatial_and_graph_paths(system):
    table = system("tables", {"values": torch.randn(2, 4, 3)})
    spatial = system(
        "spatial_motion",
        {"coordinates": torch.randn(2, 4, 4), "kind_ids": torch.zeros(2, 4, dtype=torch.long)},
    )
    graph = system(
        "graphs_knowledge",
        {
            "node_features": torch.randn(2, 4, 5),
            "edge_index": torch.tensor([[[0, 1], [2, 3]], [[1, 2], [0, 3]]]),
        },
    )
    assert table["reconstruction"].shape == (2, 4, 3)
    assert spatial["reconstruction"].shape == (2, 4, 4)
    assert graph["edge_logits"].shape == (2, 2)


def test_unknown_schema_is_rejected(system):
    with pytest.raises(ValueError, match="schema configured"):
        system("geospatial", {"values": torch.randn(2, 4, 3)})
