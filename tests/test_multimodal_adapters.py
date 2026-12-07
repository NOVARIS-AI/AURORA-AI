import pytest
import torch

from aurora.multimodal_adapters import (
    EncodedModality,
    ModalityAdapterError,
    ModalityAdapterRegistry,
    ModalityInput,
)


class FakeHyperspectralAdapter:
    modality = "hyperspectral_imaging"

    def encode(self, item, *, hidden_size):
        assert item.metadata["bands"] == 16
        return EncodedModality(
            modality=self.modality,
            embeddings=torch.ones((1, 3, hidden_size)),
            attention_mask=torch.ones((1, 3), dtype=torch.bool),
            timestamps_seconds=torch.tensor([0.0, 0.5, 1.0]),
            segment_metadata={"bands": 16},
        )


def test_registry_accepts_new_modality_without_enum_change():
    registry = ModalityAdapterRegistry()
    registry.register(FakeHyperspectralAdapter())
    encoded = registry.encode(
        ModalityInput("hyperspectral_imaging", payload=b"fixture", metadata={"bands": 16}),
        hidden_size=8,
    )
    assert encoded.embeddings.shape == (1, 3, 8)
    assert registry.registered_modalities == ("hyperspectral_imaging",)


def test_registry_rejects_duplicate_adapter():
    registry = ModalityAdapterRegistry()
    registry.register(FakeHyperspectralAdapter())
    with pytest.raises(ModalityAdapterError, match="already registered"):
        registry.register(FakeHyperspectralAdapter())


def test_encoded_modality_rejects_wrong_hidden_dimension():
    encoded = EncodedModality(
        modality="image_patch_tokens",
        embeddings=torch.ones((1, 2, 7)),
        attention_mask=torch.ones((1, 2), dtype=torch.bool),
    )
    with pytest.raises(ModalityAdapterError, match="Expected hidden size"):
        encoded.validate(expected_hidden_size=8)


def test_encoded_modality_rejects_non_finite_embeddings():
    encoded = EncodedModality(
        modality="audio_tokens",
        embeddings=torch.tensor([[[float("nan"), 0.0]]]),
        attention_mask=torch.ones((1, 1), dtype=torch.bool),
    )
    with pytest.raises(ModalityAdapterError, match="finite"):
        encoded.validate()


def test_encoded_modality_rejects_bad_timestamp_shape():
    encoded = EncodedModality(
        modality="video_frames",
        embeddings=torch.ones((1, 2, 4)),
        attention_mask=torch.ones((1, 2), dtype=torch.bool),
        timestamps_seconds=torch.tensor([0.0, 1.0, 2.0]),
    )
    with pytest.raises(ModalityAdapterError, match="shape"):
        encoded.validate()
