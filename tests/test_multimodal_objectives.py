import pytest
import torch

from aurora.multimodal_objectives import (
    MultimodalObjectiveError,
    feature_reconstruction_loss,
    graph_link_prediction_loss,
    next_token_loss,
    symmetric_contrastive_loss,
    temporal_order_loss,
)


def test_next_token_loss_and_masked_targets():
    logits = torch.randn(2, 4, 256, requires_grad=True)
    targets = torch.randint(0, 256, (2, 4))
    mask = torch.tensor([[True, True, False, False], [True, False, True, False]])
    loss = next_token_loss(logits, targets, token_mask=mask)
    loss.backward()
    assert loss.item() > 0
    assert logits.grad is not None


def test_contrastive_loss_rewards_matching_batch_pairs_and_backpropagates():
    left = torch.randn(4, 8, requires_grad=True)
    right = left.detach().clone().requires_grad_(True)
    loss = symmetric_contrastive_loss(left, right)
    loss.backward()
    assert loss.item() >= 0
    assert left.grad is not None and right.grad is not None


def test_reconstruction_loss_supports_mask():
    predictions = torch.zeros(2, 3, 4, requires_grad=True)
    targets = torch.ones(2, 3, 4)
    mask = torch.zeros(2, 3, 4, dtype=torch.bool)
    mask[:, 0, :] = True
    loss = feature_reconstruction_loss(predictions, targets, mask=mask)
    loss.backward()
    assert loss.item() == pytest.approx(1.0)


def test_temporal_and_graph_losses():
    temporal = temporal_order_loss(torch.randn(3, 4), torch.tensor([0, 1, 3]))
    edge = graph_link_prediction_loss(torch.randn(2, 5), torch.randint(0, 2, (2, 5)).float())
    assert temporal.item() > 0
    assert edge.item() > 0


def test_invalid_objective_supervision_is_rejected():
    with pytest.raises(MultimodalObjectiveError, match="temperature"):
        symmetric_contrastive_loss(torch.randn(2, 4), torch.randn(2, 4), temperature=0)
    with pytest.raises(MultimodalObjectiveError, match="select"):
        next_token_loss(torch.randn(1, 2, 8), torch.ones(1, 2, dtype=torch.long),
                        token_mask=torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(MultimodalObjectiveError, match="identical"):
        feature_reconstruction_loss(torch.randn(2, 3, 4), torch.randn(2, 3, 5))
    with pytest.raises(MultimodalObjectiveError, match="labels"):
        graph_link_prediction_loss(torch.randn(1, 2), torch.tensor([[0.0, 2.0]]))


def test_latent_prediction_loss_uses_stop_gradient_target_and_mask():
    from aurora.multimodal_objectives import latent_prediction_loss

    predictions = torch.randn(2, 5, 8, requires_grad=True)
    targets = torch.randn(2, 5, 8, requires_grad=True)
    mask = torch.tensor([[True, False, True, False, False],
                         [False, True, False, True, False]])
    loss = latent_prediction_loss(predictions, targets, mask=mask)
    loss.backward()
    assert loss.item() >= 0
    assert predictions.grad is not None
    assert targets.grad is None


def test_latent_prediction_loss_rejects_empty_or_misaligned_masks():
    from aurora.multimodal_objectives import latent_prediction_loss

    predictions = torch.randn(2, 3, 4)
    targets = torch.randn(2, 3, 4)
    with pytest.raises(MultimodalObjectiveError, match="select"):
        latent_prediction_loss(predictions, targets, mask=torch.zeros(2, 3, dtype=torch.bool))
    with pytest.raises(MultimodalObjectiveError, match="identical"):
        latent_prediction_loss(predictions, torch.randn(2, 4, 4))
