import json

import pytest
import torch

from aurora.scalable_model import AuroraScalableTransformer, ScalableModelConfig


def tiny_config(**overrides):
    values = dict(
        vocab_size=256, block_size=16, d_model=32, n_heads=4, n_layers=2,
        ff_multiplier=4, dropout=0.0, target_parameters=1, max_parameters=1_000_000,
        gradient_checkpointing=False,
    )
    values.update(overrides)
    return ScalableModelConfig(**values)


def test_scalable_model_forward_loss_and_tied_weights():
    model = AuroraScalableTransformer(tiny_config())
    tokens = torch.randint(0, 256, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 256)
    assert loss is not None and torch.isfinite(loss)
    assert model.output.weight is model.token_embedding.weight
    assert model.parameter_count() == model.parameter_count(trainable_only=True)


def test_scalable_model_causal_mask_blocks_future_leakage():
    torch.manual_seed(5)
    model = AuroraScalableTransformer(tiny_config()).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed = torch.tensor([[1, 2, 99, 100]])
    with torch.no_grad():
        a, _ = model(first)
        b, _ = model(changed)
    torch.testing.assert_close(a[:, :2], b[:, :2])


def test_config_rejects_incompatible_tokenizer_and_bad_dimensions():
    with pytest.raises(ValueError, match="byte-v1"):
        tiny_config(vocab_size=32000, tokenizer="byte-v1")
    with pytest.raises(ValueError, match="divisible"):
        tiny_config(d_model=30, n_heads=4)


def test_model_refuses_to_exceed_parameter_budget():
    with pytest.raises(ValueError, match="exceeding configured maximum"):
        AuroraScalableTransformer(tiny_config(max_parameters=10))


def test_70m_config_is_near_target_and_within_cap():
    config = ScalableModelConfig.from_json("configs/model-70m.json")
    model = AuroraScalableTransformer(config)
    count = model.parameter_count()
    assert 68_000_000 <= count <= 75_000_000
    assert abs(count - config.target_parameters) / config.target_parameters < 0.02
    assert model.output.weight is model.token_embedding.weight


def test_scalable_model_gradient_checkpointing_backpropagates():
    model = AuroraScalableTransformer(tiny_config(gradient_checkpointing=True)).train()
    tokens = torch.randint(0, 256, (1, 8))
    _, loss = model(tokens, tokens)
    assert loss is not None
    loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert torch.isfinite(model.token_embedding.weight.grad).all()
