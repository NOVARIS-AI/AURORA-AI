import pytest
import torch
from torch import nn

from aurora.objective_mixer import ObjectiveMixer
from aurora.multi_objective_training import (
    MultiObjectiveLearner,
    MultiObjectiveTrainingError,
    run_multi_objective_epoch,
)


class RegressionTask(nn.Module):
    def __init__(self, width=3):
        super().__init__()
        self.projection = nn.Linear(width, 1)

    def forward(self, batch):
        prediction = self.projection(batch["input"])
        loss = (prediction - batch["target"]).pow(2).mean()
        return {"loss": loss, "mae": (prediction - batch["target"]).abs().mean()}


def _model():
    return MultiObjectiveLearner(
        {"text": RegressionTask(), "audio": RegressionTask()},
        ObjectiveMixer({"text": 1.0, "audio": 2.0}),
    )


def _batch():
    x = torch.randn(4, 3)
    y = torch.randn(4, 1)
    return {
        "text": {"input": x, "target": y},
        "audio": {"input": x + 0.01, "target": y},
    }


def test_multi_task_forward_combines_losses_and_metrics():
    output = _model()(_batch(), epoch=1)
    assert torch.isfinite(output["loss"])
    assert set(output["task_losses"]) == {"text", "audio"}
    assert "mae" in output["task_metrics"]["text"]


def test_sparse_task_batches_update_only_participating_head():
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    audio_before = model.task_modules["audio"].projection.weight.detach().clone()
    text_before = model.task_modules["text"].projection.weight.detach().clone()
    result = run_multi_objective_epoch(
        model, [{"text": _batch()["text"]}], device=torch.device("cpu"),
        epoch=1, optimizer=optimizer,
    )
    assert result["batches"] == 1
    assert not torch.equal(text_before, model.task_modules["text"].projection.weight)
    assert torch.equal(audio_before, model.task_modules["audio"].projection.weight)


def test_unknown_task_and_empty_iterator_are_rejected():
    model = _model()
    with pytest.raises(MultiObjectiveTrainingError, match="No task module"):
        model({"video": {}})
    with pytest.raises(MultiObjectiveTrainingError, match="no batches"):
        run_multi_objective_epoch(
            model, [], device=torch.device("cpu"), epoch=1,
        )


def test_task_head_must_return_scalar_loss():
    class BadTask(nn.Module):
        def forward(self, batch):
            return torch.ones(2)
    model = MultiObjectiveLearner({"text": BadTask()}, ObjectiveMixer({"text": 1.0}))
    with pytest.raises(MultiObjectiveTrainingError, match="scalar"):
        model({"text": {}})
