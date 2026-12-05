import torch
import pytest

from aurora.training_loop import TrainingLoopError, fit


def test_fit_runs_validation_and_writes_best_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    train = [(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0]])) for _ in range(3)]
    validation = [(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0]]))]
    checkpoint = tmp_path / "best.pt"

    def compute_loss(model, batch):
        x, y = batch
        return torch.nn.functional.mse_loss(model(x), y)

    report = fit(
        model, optimizer, train, validation,
        compute_loss=compute_loss, epochs=4, patience=2,
        checkpoint_path=checkpoint,
    )
    assert report["training_started"] is True
    assert report["epochs_completed"] >= 1
    assert checkpoint.exists()
    assert len(report["checkpoint_sha256"]) == 64


def test_fit_rejects_empty_validation_and_nonfinite_loss():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = (torch.ones(1, 2), torch.ones(1, 1))
    with pytest.raises(TrainingLoopError, match="validation epoch"):
        fit(model, optimizer, [batch], [], compute_loss=lambda m, b: m(b[0]).mean(), epochs=1)
    with pytest.raises(TrainingLoopError, match="finite scalar"):
        fit(model, optimizer, [batch], [batch],
            compute_loss=lambda m, b: m(b[0]).sum() * torch.tensor(float("nan")), epochs=1)
