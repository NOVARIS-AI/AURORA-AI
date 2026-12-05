import pytest
import torch

from aurora.config import ModelConfig
from aurora.multimodal_model import AuroraMultimodalBackbone
from aurora.vision import AuroraVisionEncoder


def test_vision_encoder_returns_class_and_patch_features():
    encoder = AuroraVisionEncoder(image_size=32, patch_size=8, embed_dim=24)
    images = torch.rand(2, 3, 32, 32)
    features = encoder(images)
    assert features.shape == (2, 17, 24)


def test_vision_encoder_supports_smaller_rectangular_images():
    encoder = AuroraVisionEncoder(image_size=32, patch_size=8, embed_dim=24)
    features = encoder(torch.rand(1, 3, 16, 24))
    assert features.shape == (1, 7, 24)


def test_vision_features_flow_into_shared_multimodal_backbone():
    encoder = AuroraVisionEncoder(image_size=32, patch_size=8, embed_dim=24)
    backbone = AuroraMultimodalBackbone(
        ModelConfig(block_size=32, d_model=32, n_heads=4, n_layers=1, dropout=0.0),
        {"image": 24},
    )
    images = torch.rand(2, 3, 32, 32)
    visual_features = encoder(images)
    visual_tokens = backbone.embed_modality("image", visual_features)
    text_tokens = backbone.embed_text(torch.randint(0, 256, (2, 3)))
    hidden = backbone.forward_embeds(torch.cat([text_tokens, visual_tokens], dim=1))
    loss = backbone.text_logits(hidden).float().square().mean()
    loss.backward()
    assert hidden.shape == (2, 20, 32)
    assert encoder.patch_embedding.weight.grad is not None
    assert torch.isfinite(encoder.patch_embedding.weight.grad).all()


def test_invalid_image_shapes_and_dimensions_are_rejected():
    encoder = AuroraVisionEncoder(image_size=32, patch_size=8, embed_dim=24)
    with pytest.raises(ValueError, match="shape"):
        encoder(torch.rand(1, 1, 32, 32))
    with pytest.raises(ValueError, match="divisible"):
        encoder(torch.rand(1, 3, 30, 32))
    with pytest.raises(ValueError, match="exceed"):
        encoder(torch.rand(1, 3, 40, 32))
    with pytest.raises(ValueError, match="floating-point"):
        encoder(torch.ones(1, 3, 32, 32, dtype=torch.uint8))


def test_non_finite_pixels_are_rejected():
    encoder = AuroraVisionEncoder(image_size=32, patch_size=8, embed_dim=24)
    images = torch.rand(1, 3, 32, 32)
    images[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        encoder(images)


def test_invalid_encoder_configuration_is_rejected():
    with pytest.raises(ValueError, match="divisible"):
        AuroraVisionEncoder(image_size=30, patch_size=8)
