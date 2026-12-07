import json

import pytest
import torch

from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig


def tiny_config(**overrides):
    values = dict(
        vocab_size=256, block_size=32, d_model=32, n_layers=2,
        n_heads=4, n_kv_heads=2, ffn_hidden_size=64,
        dropout=0.0, target_parameters=1, max_parameters=1_000_000,
    )
    values.update(overrides)
    return ModernTransformerConfig(**values)


def test_modern_transformer_forward_loss_and_tied_embeddings():
    model = AuroraModernTransformer(tiny_config())
    tokens = torch.randint(0, 256, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 256)
    assert loss is not None and torch.isfinite(loss)
    assert model.output.weight is model.token_embedding.weight
    assert model.parameter_count() == model.config.estimated_parameter_count()


def test_modern_transformer_causal_attention_blocks_future_leakage():
    torch.manual_seed(13)
    model = AuroraModernTransformer(tiny_config()).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    changed = torch.tensor([[1, 2, 99, 100, 101]])
    with torch.no_grad():
        a, _ = model(first)
        b, _ = model(changed)
    torch.testing.assert_close(a[:, :2], b[:, :2])


def test_grouped_query_attention_uses_fewer_kv_heads():
    config = tiny_config(n_heads=8, n_kv_heads=2, d_model=32)
    model = AuroraModernTransformer(config)
    attention = model.blocks[0].attention
    assert attention.groups == 4
    assert attention.key.out_features == 8
    assert attention.value.out_features == 8
    assert attention.query.out_features == 32


def test_modern_config_rejects_invalid_grouping_and_rope_dimensions():
    with pytest.raises(ValueError, match="divisible by n_kv_heads"):
        tiny_config(n_heads=6, n_kv_heads=4, d_model=24)
    with pytest.raises(ValueError, match="even attention head"):
        tiny_config(d_model=35, n_heads=5, n_kv_heads=1)


def test_modern_model_respects_parameter_budget():
    with pytest.raises(ValueError, match="exceeding configured maximum"):
        AuroraModernTransformer(tiny_config(max_parameters=10))


def test_modern_70m_research_config_is_under_75m_ceiling():
    config = ModernTransformerConfig.from_json("configs/model-modern-70m-research.json")
    assert config.estimated_parameter_count() == 67_127_808
    assert config.estimated_parameter_count() <= config.max_parameters
    assert config.tokenizer == "sentencepiece-candidate-untrained"
