import pytest
import torch
from aurora.multimodal_training import (
    ObjectiveBatch, MultimodalObjectiveScheduler, MultimodalScheduleError,
    multimodal_optimizer_step,
)


def test_scheduler_selects_weighted_families_and_runs_registered_loss():
    scheduler = MultimodalObjectiveScheduler({"text": 3.0, "images": 1.0})
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    scheduler.register("text", "next_token", lambda batch: parameter.square())
    scheduler.register("images", "reconstruction", lambda batch: (parameter - 1).square())
    batches = [ObjectiveBatch("text", "next_token", {}, training_approved=True),
               ObjectiveBatch("images", "reconstruction", {}, training_approved=True)]
    families = [scheduler.run_step(batches)[1].family for _ in range(4)]
    assert families.count("text") == 3
    assert families.count("images") == 1


def test_unapproved_batch_is_rejected():
    scheduler = MultimodalObjectiveScheduler()
    scheduler.register("audio", "speech", lambda batch: torch.tensor(1.0, requires_grad=True))
    with pytest.raises(MultimodalScheduleError, match="not approved"):
        scheduler.run_step([ObjectiveBatch("audio", "speech", {})])


def test_scheduler_rejects_nonfinite_or_non_scalar_loss():
    scheduler = MultimodalObjectiveScheduler()
    scheduler.register("text", "bad", lambda batch: torch.tensor(float("nan")))
    with pytest.raises(MultimodalScheduleError, match="Non-finite"):
        scheduler.run_step([ObjectiveBatch("text", "bad", {}, training_approved=True)])
    scheduler.register("text", "vector", lambda batch: torch.ones(2), replace=True)
    with pytest.raises(MultimodalScheduleError, match="scalar"):
        scheduler.run_step([ObjectiveBatch("text", "vector", {}, training_approved=True)])


def test_optimizer_step_updates_shared_parameter():
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = MultimodalObjectiveScheduler()
    scheduler.register("graphs", "node_prediction", lambda batch: parameter.square())
    report = multimodal_optimizer_step(
        scheduler, [ObjectiveBatch("graphs", "node_prediction", {}, training_approved=True)],
        optimizer,
    )
    assert parameter.item() < 2.0
    assert report["family"] == "graphs"
    assert report["task"] == "node_prediction"


def test_metadata_only_payload_is_not_silently_accepted_as_tensor():
    scheduler = MultimodalObjectiveScheduler()
    scheduler.register("video", "prediction", lambda batch: torch.tensor(1.0, requires_grad=True))
    batch = ObjectiveBatch("video", "prediction", {"_aurora_binary_omitted": True},
                           training_approved=True)
    # The objective must explicitly reject metadata-only placeholders.
    def guarded(item):
        assert "_aurora_binary_omitted" not in item.payload
        return torch.tensor(1.0, requires_grad=True)
    scheduler.register("video", "prediction", guarded, replace=True)
    with pytest.raises(AssertionError):
        scheduler.run_step([batch])
