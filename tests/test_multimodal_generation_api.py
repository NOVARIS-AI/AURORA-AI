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
        vision_image_size=16,
        vision_patch_size=8,
    )


def test_autoregressive_byte_generation_grows_prompt(system):
    prompt = torch.tensor([[65, 66], [67, 68]], dtype=torch.long)
    output = system.generate_text_tokens(prompt, max_new_tokens=3)
    assert output.shape == (2, 5)
    assert torch.equal(output[:, :2], prompt)


def test_sampling_generation_and_zero_new_tokens(system):
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    output = system.generate_text_tokens(prompt, max_new_tokens=2, temperature=0.8, top_k=8)
    assert output.shape == (1, 5)
    unchanged = system.generate_text_tokens(prompt, max_new_tokens=0)
    assert torch.equal(unchanged, prompt)


def test_text_generation_rejects_invalid_prompt_and_limits(system):
    with pytest.raises(GenerationError, match="prompt_token_ids"):
        system.generate_text_tokens(torch.ones(2, 2))
    with pytest.raises(GenerationError, match="vocabulary"):
        system.generate_text_tokens(torch.tensor([[256]]))
    with pytest.raises(GenerationError, match="block_size"):
        system.generate_text_tokens(torch.tensor([[1]]), max_new_tokens=17)


def test_typed_image_audio_video_and_structured_outputs(system):
    hidden = torch.randn(2, 4, 16)
    image = system.generate_from_hidden("images", hidden)
    audio = system.generate_from_hidden("audio", hidden, metadata={"sample_rate_hz": 16000})
    video = system.generate_from_hidden("video", hidden)
    table = system.generate_from_hidden("tables", hidden)
    assert image.payload["patches"].shape == (2, 4, 3, 8, 8)
    assert audio.payload["waveform"].shape == (2, 1, 4 * 320)
    assert video.payload["frame_patches"].shape == (2, 4, 3, 8, 8)
    assert table.payload["values"].shape == (2, 4, 3)
    assert audio.metadata["sample_rate_hz"] == 16000


def test_typed_spatial_output_and_missing_head_error(system):
    hidden = torch.randn(1, 3, 16)
    spatial = system.generate_from_hidden("spatial_motion", hidden)
    assert spatial.payload["coordinates_or_actions"].shape == (1, 3, 4)
    graph = system.generate_from_hidden("graphs_knowledge", hidden)
    assert graph.payload["node_features"].shape == (1, 3, 5)
    assert graph.payload["adjacency"].shape == (1, 3, 3)


def test_hidden_generation_rejects_wrong_width(system):
    with pytest.raises(GenerationError, match="d_model"):
        system.generate_from_hidden("images", torch.randn(1, 2, 8))
