import pytest
import torch

from aurora import AuroraTransformer, ModelConfig
from aurora.evaluation import evaluate_next_token_loss


def test_evaluation_scores_every_next_token_and_restores_training_mode():
    model = AuroraTransformer(
        ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1, dropout=0.0)
    )
    model.train()
    tokens = torch.arange(33, dtype=torch.long).remainder(256)
    loss, count = evaluate_next_token_loss(model, tokens, block_size=8, device="cpu")
    assert count == 25
    assert torch.isfinite(torch.tensor(loss))
    assert model.training


def test_evaluation_rejects_short_or_invalid_inputs():
    model = AuroraTransformer(
        ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1)
    )
    with pytest.raises(ValueError, match="more tokens than block_size"):
        evaluate_next_token_loss(model, torch.arange(8), block_size=8)
    with pytest.raises(ValueError, match="one-dimensional"):
        evaluate_next_token_loss(model, torch.ones((2, 3), dtype=torch.long), block_size=8)
    with pytest.raises(ValueError, match="block_size"):
        evaluate_next_token_loss(model, torch.tensor([1, 2]), block_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_next_token_loss(model, torch.arange(10), block_size=4, batch_size=0)


def test_evaluation_restores_eval_mode():
    model = AuroraTransformer(
        ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1)
    ).eval()
    evaluate_next_token_loss(model, torch.tensor([1, 2, 3, 4]), block_size=2)
    assert not model.training
