import pytest
import torch

from aurora.multimodal_trainer import AuroraMultimodalTrainer, MultimodalTrainingError


def test_registered_objective_performs_optimizer_step():
    model = torch.nn.Linear(4, 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    trainer = AuroraMultimodalTrainer(optimizer, model.parameters())
    before = model.weight.detach().clone()
    logits = model(torch.randn(3, 4))
    targets = torch.tensor([1, 2, 3])
    report = trainer.step_objective("temporal_order", logits, targets)
    assert report["step"] == 1
    assert report["objective"] == "temporal_order"
    assert not torch.equal(before, model.weight.detach())


def test_weighted_multitask_step_and_unknown_objective_guard():
    model = torch.nn.Linear(4, 4)
    trainer = AuroraMultimodalTrainer(torch.optim.SGD(model.parameters(), lr=0.01))
    output = model(torch.randn(3, 4))
    loss_a = output.pow(2).mean()
    loss_b = (output - 1).pow(2).mean()
    report = trainer.step_weighted_losses(
        {"feature_reconstruction": loss_a, "next_token": loss_b},
        {"feature_reconstruction": 0.5, "next_token": 1.0},
    )
    assert report["objective"] == "weighted_multimodal"
    assert set(report["task_losses"]) == {"feature_reconstruction", "next_token"}
    with pytest.raises(MultimodalTrainingError, match="Unknown objective"):
        trainer.step_objective("invented_task", output, torch.ones_like(output))


def test_invalid_weights_and_nonfinite_loss_are_blocked():
    model = torch.nn.Linear(2, 2)
    trainer = AuroraMultimodalTrainer(torch.optim.SGD(model.parameters(), lr=0.1))
    output = model(torch.randn(2, 2))
    loss = output.pow(2).mean()
    with pytest.raises(MultimodalTrainingError, match="non-negative"):
        trainer.step_weighted_losses({"feature_reconstruction": loss}, {"feature_reconstruction": -1})
    with pytest.raises(MultimodalTrainingError, match="positive"):
        trainer.step_weighted_losses({"feature_reconstruction": loss}, {"feature_reconstruction": 0})
