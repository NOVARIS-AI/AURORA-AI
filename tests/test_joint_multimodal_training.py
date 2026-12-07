import torch
import pytest
from torch import nn

from aurora.multimodal_adapters import EncodedModality
from aurora.joint_multimodal_training import (
    JointMultimodalError,
    JointMultimodalLearner,
    run_joint_multimodal_epoch,
    symmetric_contrastive_loss,
)


class ToyEncoder(nn.Module):
    def __init__(self, in_features=6, hidden=8):
        super().__init__()
        self.proj = nn.Linear(in_features, hidden)

    def forward(self, values):
        tokens = self.proj(values)
        return EncodedModality(
            "toy", tokens,
            torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device),
        )


def _batch():
    a = torch.randn(4, 3, 6)
    b = a + 0.05 * torch.randn_like(a)
    return {"alpha": a, "beta": b}


def _model():
    return JointMultimodalLearner(
        {"alpha": ToyEncoder(), "beta": ToyEncoder()},
        hidden_size=8, projection_size=4,
    )


def test_pairwise_contrastive_loss_is_finite_and_differentiable():
    a = torch.randn(4, 8, requires_grad=True)
    b = torch.randn(4, 8, requires_grad=True)
    loss = symmetric_contrastive_loss(a, b)
    loss.backward()
    assert torch.isfinite(loss)
    assert a.grad is not None and b.grad is not None


def test_joint_model_and_training_epoch_update_weights():
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.projections["alpha"].projection.weight.detach().clone()
    result = run_joint_multimodal_epoch(
        model, [_batch(), _batch()], device=torch.device("cpu"),
        optimizer=optimizer, gradient_accumulation=2,
    )
    assert result["batches"] == 2
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert not torch.equal(before, model.projections["alpha"].projection.weight)


def test_joint_model_rejects_single_modality_and_unknown_names():
    model = _model()
    with pytest.raises(JointMultimodalError, match="at least two"):
        model({"alpha": torch.randn(4, 3, 6)})
    with pytest.raises(JointMultimodalError, match="No encoder"):
        model({"alpha": torch.randn(4, 3, 6), "unknown": torch.randn(4, 3, 6)})


def test_epoch_rejects_empty_data():
    with pytest.raises(JointMultimodalError, match="no batches"):
        run_joint_multimodal_epoch(_model(), [], device=torch.device("cpu"))
