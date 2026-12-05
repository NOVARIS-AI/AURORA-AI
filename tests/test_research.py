import hashlib
import json

import pytest
import torch

from aurora.research import (
    append_experiment,
    load_experiments,
    render_comparison_report,
    run_benchmark,
)
from aurora import AuroraTransformer, ModelConfig


def _make_checkpoint(tmp_path, training_text):
    training_path = tmp_path / "train.txt"
    training_path.write_text(training_text, encoding="utf-8")
    config = ModelConfig(block_size=8, d_model=16, n_heads=2, n_layers=1, dropout=0.0)
    model = AuroraTransformer(config)
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "training_data_sha256": hashlib.sha256(
                training_path.read_bytes()
            ).hexdigest(),
            "steps": 10,
            "seed": 3,
        },
        checkpoint_path,
    )
    return checkpoint_path, training_path


def test_benchmark_records_model_and_baseline_metrics(tmp_path):
    checkpoint, training = _make_checkpoint(tmp_path, "AURORA learns patterns. " * 20)
    evaluation = tmp_path / "eval.txt"
    evaluation.write_text("A different held out corpus. " * 20, encoding="utf-8")
    record = run_benchmark(checkpoint, training, evaluation, batch_size=4, device="cpu")

    assert record["benchmark"] == "aurora-byte-lm-v1"
    assert record["data"]["scored_next_byte_targets"] > 0
    assert record["model"]["unique_parameter_count"] > 0
    assert record["execution"]["external_provider_api_used"] is False
    assert set(record["metrics"]) >= {
        "model_loss_nats_per_byte",
        "uniform_loss_nats_per_byte",
        "training_unigram_loss_nats_per_byte",
        "improvement_vs_uniform_percent",
    }


def test_benchmark_rejects_training_data_as_evaluation(tmp_path):
    checkpoint, training = _make_checkpoint(tmp_path, "same corpus " * 30)
    with pytest.raises(ValueError, match="different files"):
        run_benchmark(checkpoint, training, training, device="cpu")


def test_registry_round_trip_and_report_separates_datasets(tmp_path):
    registry = tmp_path / "research.jsonl"
    record = {
        "schema_version": 1,
        "tokenizer": "utf8-byte-v1",
        "data": {"evaluation_sha256": "dataset-one"},
        "model": {
            "config": {"d_model": 16, "n_heads": 2, "n_layers": 1, "block_size": 8},
            "unique_parameter_count": 1000,
        },
        "metrics": {
            "model_loss_nats_per_byte": 2.0,
            "model_perplexity": 7.39,
            "improvement_vs_uniform_percent": 10.0,
            "improvement_vs_training_unigram_percent": 5.0,
        },
    }
    append_experiment(record, registry)
    second = json.loads(json.dumps(record))
    second["data"]["evaluation_sha256"] = "dataset-two"
    append_experiment(second, registry)
    loaded = load_experiments(registry)
    report = render_comparison_report(loaded)
    assert len(loaded) == 2
    assert "Comparison group 1" in report
    assert "Comparison group 2" in report
    assert "not general-intelligence scores" in report


def test_registry_rejects_invalid_schema_and_corrupt_jsonl(tmp_path):
    registry = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError, match="schema_version"):
        append_experiment({"schema_version": 2}, registry)
    registry.write_text("{broken json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_experiments(registry)
