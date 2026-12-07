import pytest
import torch
from aurora.config import ModelConfig
from aurora.multimodal_training import MultimodalObjectiveScheduler
from aurora.multimodal_system import AuroraMultimodalSystem
from aurora.task_objectives import register_default_objectives
from aurora.unified_multimodal_engine import UnifiedMultimodalTrainingEngine
from aurora.multimodal_batch_pipeline import (
    MultimodalBatchPreparationError, prepare_shared_model_objective_batch,
)


def provenance(**changes):
    result = {
        "sample_id": "sample-1", "source_id": "source-1", "content_sha256": "a" * 64,
        "split": "train", "rights_status": "cleared", "privacy_status": "approved",
        "quality_status": "approved", "training_status": "approved", "safety_status": "approved",
    }
    result.update(changes)
    return result


@pytest.fixture
def system():
    return AuroraMultimodalSystem(
        ModelConfig(block_size=32, d_model=16, n_heads=4, n_layers=1, dropout=0.0),
        structured_input_dims={"tables": 3, "scientific_data": 2},
        spatial_input_dims={"spatial_motion": 4},
        graph_node_feature_dim=5, vision_image_size=16, vision_patch_size=8,
    )


def test_text_batch_runs_shared_forward_and_updates_weights(system):
    scheduler = MultimodalObjectiveScheduler({"text": 1.0})
    register_default_objectives(scheduler)
    optimizer = torch.optim.AdamW(system.parameters(), lr=1e-3)
    engine = UnifiedMultimodalTrainingEngine(system, optimizer, scheduler)
    raw = {
        "modality": "text", "inputs": {"token_ids": torch.randint(0, 256, (2, 8))},
        "targets": {"target_ids": torch.randint(0, 256, (2, 8))},
        "provenance": provenance(), "training_approved": True,
    }
    before = [p.detach().clone() for p in system.parameters()]
    result = engine.train_prepared([raw], prepare_shared_model_objective_batch)
    assert result["family"] == "text" and result["task"] == "next_token"
    assert any(not torch.equal(a, b) for a, b in zip(before, system.parameters()))


def test_image_and_video_objective_shapes_are_wired(system):
    image = prepare_shared_model_objective_batch(system, {
        "modality": "images", "inputs": {"pixels": torch.randn(2, 3, 16, 16)},
        "targets": {"target": torch.randn(2, 4, 3, 8, 8)},
        "provenance": provenance(), "training_approved": True,
    })
    assert (image.family, image.task) == ("images", "reconstruction")
    video = prepare_shared_model_objective_batch(system, {
        "modality": "video", "inputs": {"frames": torch.randn(2, 3, 3, 16, 16)},
        "targets": {"target_order": torch.tensor([0, 1])},
        "provenance": provenance(), "training_approved": True,
    })
    assert (video.family, video.task) == ("video", "temporal_order")


def test_missing_approval_is_carried_through_without_upgrading(system):
    raw = {
        "modality": "text", "inputs": {"token_ids": torch.randint(0, 256, (1, 4))},
        "targets": {"target_ids": torch.randint(0, 256, (1, 4))},
        "provenance": provenance(training_status="pending"), "training_approved": False,
    }
    batch = prepare_shared_model_objective_batch(system, raw)
    assert batch.training_approved is False
    assert batch.provenance["training_status"] == "pending"


def test_unsupported_modality_and_invalid_forward_are_rejected(system):
    with pytest.raises(MultimodalBatchPreparationError, match="Unsupported modality"):
        prepare_shared_model_objective_batch(system, {
            "modality": "unknown", "inputs": {}, "targets": {},
            "provenance": provenance(), "training_approved": True,
        })
    with pytest.raises(MultimodalBatchPreparationError, match="Shared model forward failed"):
        prepare_shared_model_objective_batch(system, {
            "modality": "images", "inputs": {}, "targets": {"target": torch.randn(1)},
            "provenance": provenance(), "training_approved": True,
        })
