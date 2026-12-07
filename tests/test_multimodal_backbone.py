import torch

from aurora.multimodal_adapters import EncodedModality
from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig


def _tiny_model():
    config = ModernTransformerConfig(
        vocab_size=64, block_size=32, d_model=16, n_layers=2,
        n_heads=4, n_kv_heads=2, ffn_hidden_size=32,
        target_parameters=1, max_parameters=100_000,
    )
    return AuroraModernTransformer(config)


def test_shared_backbone_accepts_preencoded_modality_embeddings():
    model = _tiny_model()
    embeddings = torch.randn(2, 7, 16)
    logits, loss = model.forward_embeddings(embeddings)
    assert logits.shape == (2, 7, 64)
    assert loss is None


def test_shared_backbone_jointly_processes_multiple_modalities():
    model = _tiny_model()
    image = EncodedModality(
        "images_and_diagrams", torch.randn(2, 4, 16),
        torch.ones(2, 4, dtype=torch.bool),
    )
    audio = EncodedModality(
        "audio_and_speech", torch.randn(2, 3, 16),
        torch.ones(2, 3, dtype=torch.bool),
        timestamps_seconds=torch.tensor([0.0, 0.1, 0.2]),
    )
    logits, _ = model.forward_multimodal([image, audio])
    assert logits.shape == (2, 7, 64)


def test_shared_backbone_rejects_padded_sequences_until_masked_attention_exists():
    model = _tiny_model()
    padded = EncodedModality(
        "images_and_diagrams", torch.randn(1, 3, 16),
        torch.tensor([[True, True, False]]),
    )
    try:
        model.forward_multimodal([padded])
    except ValueError as exc:
        assert "Padded modality sequences" in str(exc)
    else:
        raise AssertionError("Expected padded input to be rejected.")
