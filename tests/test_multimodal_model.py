import pytest
import torch

from aurora.config import ModelConfig
from aurora.multimodal_model import AuroraMultimodalBackbone


def _model():
    return AuroraMultimodalBackbone(
        ModelConfig(block_size=16, d_model=16, n_heads=4, n_layers=1, dropout=0.0),
        {"image": 8, "audio": 12, "video": 10, "spatial": 6},
    )


def test_text_and_image_segments_share_backbone_and_produce_text_logits():
    model = _model()
    text = model.embed_text(torch.randint(0, 256, (2, 3)))
    image = model.embed_modality("image", torch.randn(2, 2, 8))
    mixed = torch.cat([text, image], dim=1)

    hidden = model.forward_embeds(mixed)
    logits = model.text_logits(hidden)

    assert hidden.shape == (2, 5, 16)
    assert logits.shape == (2, 5, 256)


def test_audio_video_and_spatial_projectors_map_to_shared_width():
    model = _model()
    for name, width in (("audio", 12), ("video", 10), ("spatial", 6)):
        projected = model.embed_modality(name, torch.randn(1, 4, width))
        assert projected.shape == (1, 4, 16)


def test_attention_mask_and_noncausal_mode_are_supported():
    model = _model()
    embeds = model.embed_modality("image", torch.randn(2, 4, 8))
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    output = model.forward_embeds(embeds, attention_mask=mask, causal=False)
    assert output.shape == (2, 4, 16)


def test_unknown_modality_and_wrong_feature_width_are_rejected():
    model = _model()
    with pytest.raises(ValueError, match="Unsupported"):
        model.embed_modality("music", torch.randn(1, 2, 8))
    with pytest.raises(ValueError, match="final dimension"):
        model.embed_modality("image", torch.randn(1, 2, 7))


def test_sequence_limit_is_enforced():
    model = _model()
    embeds = model.embed_modality("image", torch.randn(1, 17, 8))
    with pytest.raises(ValueError, match="block_size"):
        model.forward_embeds(embeds)
