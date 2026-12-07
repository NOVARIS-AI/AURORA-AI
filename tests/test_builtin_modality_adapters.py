import pytest
import torch

from aurora.multimodal_adapters import ModalityAdapterError, ModalityAdapterRegistry, ModalityInput
from aurora.builtin_modality_adapters import register_builtin_adapters


def test_builtin_registry_routes_core_modalities_to_shared_contract():
    registry = register_builtin_adapters(
        ModalityAdapterRegistry(), hidden_size=16, sensor_feature_count=3,
        graph_node_feature_count=4, biological_vocab_size=32,
    )
    assert set(registry.registered_modalities) == {
        "images_and_diagrams", "audio_and_speech", "video_and_temporal_events",
        "scientific_and_sensor_data", "geospatial", "graphs_and_networks",
        "3d_geometry_and_point_clouds", "biological_sequences",
    }

    cases = [
        ModalityInput("images_and_diagrams", {"images": torch.randn(1, 3, 32, 32)}),
        ModalityInput("audio_and_speech", {"waveform": torch.randn(1, 1, 800),
                                            "sample_rate_hz": 16000}),
        ModalityInput("video_and_temporal_events", {
            "frames": torch.randn(1, 2, 3, 32, 32),
            "timestamps_seconds": torch.tensor([0.0, 0.5]),
        }),
        ModalityInput("scientific_and_sensor_data", {
            "values": torch.randn(1, 4, 3), "units": "m/s^2",
            "timestamps_seconds": torch.tensor([0.0, 1.0, 2.0, 3.0]),
        }),
        ModalityInput("geospatial", {"values": torch.randn(1, 3, 3)},
                      {"coordinate_reference_system": "EPSG:4326", "coordinate_units": "degrees"}),
        ModalityInput("graphs_and_networks", {
            "node_features": torch.randn(1, 3, 4),
            "adjacency": torch.tensor([[[0, 1, 0], [0, 0, 1], [0, 0, 0]]], dtype=torch.bool),
        }),
        ModalityInput("3d_geometry_and_point_clouds", {
            "points": torch.randn(1, 5, 3),
        }, {"coordinate_frame": "world", "coordinate_units": "meters"}),
        ModalityInput("biological_sequences", {"token_ids": torch.tensor([[1, 2, 3, 4]])},
                      {"tokenizer": "amino_acid_v1"}),
    ]
    for item in cases:
        encoded = registry.encode(item, hidden_size=16)
        assert encoded.modality == item.modality
        assert encoded.embeddings.shape[0] == 1
        assert encoded.embeddings.shape[-1] == 16
        encoded.validate(expected_hidden_size=16)


def test_builtin_adapters_reject_untyped_payloads():
    registry = register_builtin_adapters(
        ModalityAdapterRegistry(), hidden_size=8, sensor_feature_count=2,
        graph_node_feature_count=2, biological_vocab_size=8,
    )
    with pytest.raises(ModalityAdapterError, match="tensor mapping"):
        registry.encode(ModalityInput("images_and_diagrams", b"raw-file-bytes"), hidden_size=8)
