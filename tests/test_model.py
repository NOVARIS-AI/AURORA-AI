import pytest
import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    text = "AURORA — hello 🌍"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_model_logits_and_loss_shapes():
    config = ModelConfig(block_size=16, d_model=32, n_heads=4, n_layers=2, dropout=0.0)
    model = AuroraTransformer(config)
    inputs = torch.randint(0, config.vocab_size, (2, 12))
    targets = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(inputs, targets)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None
    assert torch.isfinite(loss)


def test_input_and_output_embeddings_are_tied_once():
    model = AuroraTransformer(
        ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1)
    )
    assert model.output.weight is model.token_embedding.weight


def test_causal_mask_prevents_future_tokens_affecting_past_logits():
    torch.manual_seed(7)
    config = ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1, dropout=0.0)
    model = AuroraTransformer(config).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 2, 99, 100]])
    with torch.no_grad():
        logits_a, _ = model(first)
        logits_b, _ = model(changed_future)
    torch.testing.assert_close(logits_a[:, :2], logits_b[:, :2])


def test_model_rejects_invalid_token_ids_and_target_shapes():
    model = AuroraTransformer(
        ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1)
    )
    with pytest.raises(ValueError, match="outside"):
        model(torch.tensor([[256]]))
    with pytest.raises(ValueError, match="same shape"):
        model(torch.ones((1, 3), dtype=torch.long), torch.ones((1, 2), dtype=torch.long))


def test_generation_adds_requested_tokens():
    config = ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1, dropout=0.0)
    model = AuroraTransformer(config)
    prompt = torch.tensor([[65, 85, 82]])
    output = model.generate(prompt, max_new_tokens=4, top_k=5)
    assert output.shape == (1, 7)
