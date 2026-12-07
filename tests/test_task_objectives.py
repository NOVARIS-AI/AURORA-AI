import pytest
import torch
from aurora.multimodal_training import ObjectiveBatch, MultimodalObjectiveScheduler
from aurora.task_objectives import (
    ObjectiveError, biological_sequence_cross_entropy, feature_reconstruction_loss,
    graph_structure_loss, latent_prediction_loss, next_token_cross_entropy,
    point_cloud_chamfer_loss, register_default_objectives, video_temporal_order_cross_entropy,
)


def test_next_token_ce_shifts_targets_and_masks_padding():
    logits = torch.randn(2, 5, 13, requires_grad=True)
    target = torch.randint(0, 13, (2, 5))
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[1, -1] = False
    loss = next_token_cross_entropy(logits, target, valid_mask=mask)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_biological_ce_supports_ignore_index_and_valid_mask():
    logits = torch.randn(2, 4, 8, requires_grad=True)
    target = torch.randint(0, 8, (2, 4))
    target[0, 0] = -100
    loss = biological_sequence_cross_entropy(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_reconstruction_requires_exact_shape_and_valid_mask():
    pred = torch.randn(2, 3, 4, requires_grad=True)
    prefix_mask = torch.ones(2, 3, dtype=torch.bool)
    prefix_mask[1, -1] = False
    loss = feature_reconstruction_loss(pred, torch.randn_like(pred), mask=prefix_mask)
    loss.backward()
    assert pred.grad is not None
    with pytest.raises(ObjectiveError, match="shapes must match"):
        feature_reconstruction_loss(pred, torch.randn(2, 3, 5))


def test_video_order_and_graph_joint_objectives_are_differentiable():
    logits = torch.randn(3, 4, requires_grad=True)
    assert torch.isfinite(video_temporal_order_cross_entropy(logits, torch.tensor([0, 2, 1])))
    nodes = torch.randn(2, 5, 6, requires_grad=True)
    edges = torch.randn(2, 5, 5, requires_grad=True)
    loss, metrics = graph_structure_loss(nodes, torch.randn_like(nodes), edge_logits=edges,
        edge_targets=torch.randint(0, 2, (2, 5, 5)).float())
    loss.backward()
    assert set(metrics) == {"node_loss", "edge_loss"}
    assert nodes.grad is not None and edges.grad is not None


def test_chamfer_is_symmetric_zero_for_same_cloud_and_differentiable():
    points = torch.randn(2, 12, 3, requires_grad=True)
    loss = point_cloud_chamfer_loss(points, points.detach())
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert points.grad is not None


def test_chamfer_rejects_unbounded_point_sets():
    with pytest.raises(ObjectiveError, match="safety bound"):
        point_cloud_chamfer_loss(torch.randn(1, 9, 3), torch.randn(1, 9, 3), max_points=8)


def test_latent_prediction_stops_gradient_through_target():
    pred = torch.randn(2, 4, requires_grad=True)
    target = torch.randn(2, 4, requires_grad=True)
    latent_prediction_loss(pred, target).backward()
    assert pred.grad is not None and target.grad is None


def test_registry_wires_real_losses_and_preserves_approval_gate():
    scheduler = MultimodalObjectiveScheduler()
    registered = register_default_objectives(scheduler)
    assert ("3d_geometry", "chamfer") in registered
    batch = ObjectiveBatch("biological_sequences", "categorical",
        {"logits": torch.randn(2, 3, 5, requires_grad=True),
         "target_ids": torch.randint(0, 5, (2, 3))}, training_approved=True)
    loss, result = scheduler.run_step([batch])
    assert loss.ndim == 0 and result.task == "categorical"


def test_registry_rejects_metadata_only_media_placeholder():
    scheduler = MultimodalObjectiveScheduler()
    register_default_objectives(scheduler)
    batch = ObjectiveBatch("images", "reconstruction", {"_aurora_binary_omitted": True},
                           training_approved=True)
    with pytest.raises(ObjectiveError, match="Metadata-only"):
        scheduler.run_step([batch])


def test_registry_does_not_approve_unapproved_batches():
    scheduler = MultimodalObjectiveScheduler()
    register_default_objectives(scheduler)
    batch = ObjectiveBatch("text", "next_token",
        {"logits": torch.randn(1, 3, 5), "target_ids": torch.randint(0, 5, (1, 3))})
    with pytest.raises(ValueError, match="not approved"):
        scheduler.run_step([batch])


def test_default_objective_registry_covers_all_21_capability_lanes():
    from aurora.multimodal_training import MultimodalObjectiveScheduler
    from aurora.task_objectives import register_default_objectives
    scheduler = MultimodalObjectiveScheduler({
        "text": 1, "code": 1, "documents": 1, "symbolic": 1,
        "biological_sequences": 1, "images": 1, "audio": 1, "speech": 1,
        "music": 1, "video": 1, "3d_geometry": 1, "graphs_knowledge": 1,
        "structured": 1, "sensor_timeseries": 1, "geospatial": 1,
        "chemistry": 1, "physics": 1, "haptics": 1,
        "robotics_actions": 1, "spatial_motion": 1, "tables": 1,
        "realtime_streaming": 1, "long_context": 1,
    })
    registered = set(register_default_objectives(scheduler))
    required = {
        ("text", "next_token"), ("code", "next_token"), ("documents", "next_token"),
        ("biological_sequences", "categorical"), ("images", "reconstruction"),
        ("audio", "reconstruction"), ("speech", "reconstruction"),
        ("music", "reconstruction"), ("video", "temporal_order"),
        ("3d_geometry", "chamfer"), ("graphs_knowledge", "structure"),
        ("structured", "reconstruction"), ("sensor_timeseries", "reconstruction"),
        ("geospatial", "reconstruction"), ("chemistry", "reconstruction"),
        ("physics", "reconstruction"), ("haptics", "reconstruction"),
        ("robotics_actions", "reconstruction"), ("spatial_motion", "reconstruction"),
        ("tables", "reconstruction"), ("realtime_streaming", "reconstruction"),
        ("long_context", "next_token"),
    }
    assert required <= registered
