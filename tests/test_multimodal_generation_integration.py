import torch

from aurora.multimodal_adapters import EncodedModality
from aurora.multimodal_generation import ModalityGeneratorRegistry, TextNextTokenGenerator
from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig


def _tiny_model():
    config = ModernTransformerConfig(
        vocab_size=64, block_size=32, d_model=16, n_layers=2,
        n_heads=4, n_kv_heads=2, ffn_hidden_size=32,
        target_parameters=1, max_parameters=100_000,
    )
    return AuroraModernTransformer(config)


def test_fused_modalities_route_through_shared_states_to_text_output_head():
    model = _tiny_model()
    registry = ModalityGeneratorRegistry()
    registry.register(TextNextTokenGenerator(model.output))
    image = EncodedModality(
        "images_and_diagrams", torch.randn(2, 4, 16),
        torch.ones(2, 4, dtype=torch.bool),
    )
    sensor = EncodedModality(
        "scientific_and_sensor_data", torch.randn(2, 3, 16),
        torch.ones(2, 3, dtype=torch.bool),
    )
    result = model.generate_multimodal(
        [image, sensor],
        target_modality="text_and_code",
        generator_registry=registry,
        metadata={"tokenizer": "byte-v1"},
    )
    assert result.payload["token_ids"].shape == (2, 1)
    assert result.payload["logits"].shape == (2, 64)
