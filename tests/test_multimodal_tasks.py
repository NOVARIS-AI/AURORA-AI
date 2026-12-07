import pytest
import torch

from aurora.config import ModelConfig
from aurora.multimodal_system import AuroraMultimodalSystem
from aurora.multimodal_tasks import MultimodalTaskError, compute_modality_loss, make_patch_mask, make_video_order_variants


@pytest.fixture
def system():
    return AuroraMultimodalSystem(
        ModelConfig(block_size=32, d_model=16, n_heads=4, n_layers=1, dropout=0.0),
        structured_input_dims={"tables": 3},
        spatial_input_dims={"spatial_motion": 4, "3d_geometry": 3},
        graph_node_feature_dim=5,
        vision_image_size=16,
        vision_patch_size=8,
    )


def test_symbolic_and_numeric_tasks_backpropagate(system):
    text = compute_modality_loss(system, {
        "modality": "code",
        "inputs": {"token_ids": torch.randint(0, 256, (2, 7))},
    })
    table = compute_modality_loss(system, {
        "modality": "tables",
        "inputs": {"values": torch.randn(2, 5, 3)},
    })
    assert text.item() > 0 and table.item() >= 0
    (text + table).backward()
    assert system.symbolic_encoder.embedding.weight.grad is not None


def test_masked_image_audio_spatial_and_video_tasks(system):
    pixels = torch.randn(2, 3, 16, 16)
    patch_mask = make_patch_mask(2, 4, seed=42)
    image_loss = compute_modality_loss(system, {
        "modality": "images", "inputs": {"pixels": pixels, "patch_mask": patch_mask},
    })
    audio_loss = compute_modality_loss(system, {
        "modality": "audio", "inputs": {"waveform": torch.randn(2, 1, 1280)},
    })
    spatial_loss = compute_modality_loss(system, {
        "modality": "spatial_motion",
        "inputs": {"coordinates": torch.randn(2, 5, 4), "kind_ids": torch.zeros(2, 5, dtype=torch.long)},
    })
    video_loss = compute_modality_loss(system, {
        "modality": "video",
        "inputs": {"frames": torch.randn(2, 3, 3, 16, 16), "order_labels": torch.tensor([0, 2])},
    })
    assert all(torch.isfinite(value) for value in (image_loss, audio_loss, spatial_loss, video_loss))


def test_graph_task_samples_negative_edges_and_invalid_batches_fail(system):
    loss = compute_modality_loss(system, {
        "modality": "graphs_knowledge",
        "inputs": {
            "node_features": torch.randn(2, 4, 5),
            "edge_index": torch.tensor([[[0, 1]], [[1, 2]]]),
        },
    })
    assert torch.isfinite(loss)
    with pytest.raises(MultimodalTaskError, match="S>=2"):
        compute_modality_loss(system, {
            "modality": "text", "inputs": {"token_ids": torch.ones(1, 1, dtype=torch.long)},
        })



def test_video_order_variants_are_four_distinct_labelled_permutations():
    frames = torch.arange(4).reshape(1, 4, 1, 1, 1).float()
    variants = make_video_order_variants(frames)
    assert [int(item["order_labels"].item()) for item in variants] == [0, 1, 2, 3]
    assert len({tuple(item["frames"].flatten().tolist()) for item in variants}) == 4


def test_symbolic_midi_events_use_shared_token_training_path(system):
    loss = compute_modality_loss(system, {
        "modality": "music",
        "inputs": {"token_ids": torch.randint(0, 256, (1, 12))},
    })
    assert torch.isfinite(loss)
    loss.backward()
    assert system.symbolic_encoder.embedding.weight.grad is not None



def test_biological_sequence_objective_and_point_cloud_chamfer_backpropagate(system):
    biological = compute_modality_loss(system, {
        "modality": "biological_sequences",
        "inputs": {"token_ids": torch.randint(0, 32, (2, 8))},
    })
    points = torch.randn(2, 12, 3)
    geometry = compute_modality_loss(system, {
        "modality": "3d_geometry",
        "inputs": {"coordinates": points, "kind_ids": torch.zeros(2, 12, dtype=torch.long)},
    })
    assert torch.isfinite(biological) and torch.isfinite(geometry)
    (biological + geometry).backward()
    assert system.biological_sequence_decoder.output.weight.grad is not None
    assert system.point_cloud_decoder.coordinates[1].weight.grad is not None


def test_graph_objective_trains_node_features_and_edges(system):
    loss = compute_modality_loss(system, {
        "modality": "graphs_knowledge",
        "inputs": {
            "node_features": torch.randn(2, 4, 5),
            "edge_index": torch.tensor([[[0, 1]], [[1, 2]]]),
        },
    })
    assert torch.isfinite(loss)
    loss.backward()
    assert system.graph_structure_decoder.node_features[1].weight.grad is not None
