from aurora.compute_benchmark import benchmark_candidate
from aurora.modern_transformer import ModernTransformerConfig


def tiny_config():
    return ModernTransformerConfig(
        vocab_size=320, block_size=32, d_model=32, n_layers=2,
        n_heads=4, n_kv_heads=2, ffn_hidden_size=64,
        tokenizer="sentencepiece-candidate-untrained",
        target_parameters=1, max_parameters=100_000,
    )


def test_synthetic_benchmark_runs_backward_without_optimizer_step():
    report = benchmark_candidate(
        tiny_config(), device_name="cpu", batch_size=1,
        sequence_length=16, warmup_steps=0, measured_steps=1,
    )
    assert report["status"] == "passed"
    assert report["optimizer_steps"] == 0
    assert report["training_started"] is False
    assert report["weights_updated"] is False
    assert report["synthetic_data_only"] is True
    assert report["tokens_per_second"] > 0


def test_benchmark_rejects_sequence_longer_than_model_context():
    import pytest
    with pytest.raises(ValueError, match="block_size"):
        benchmark_candidate(tiny_config(), sequence_length=33)
