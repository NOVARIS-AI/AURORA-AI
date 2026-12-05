"""Tiny end-to-end training smoke test; this is not a capability benchmark."""

import hashlib
import json
import sys

import pytest
import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig
from aurora.data import split_tokens
from aurora.learning_gate import build_learning_gate_report
from scripts import train


def test_tiny_training_checkpoint_reload_evaluation_and_generation(tmp_path, monkeypatch):
    corpus = tmp_path / "synthetic-smoke.txt"
    corpus.write_text("AURORA training pipeline smoke test. " * 100, encoding="utf-8")
    config_path = tmp_path / "tiny.json"
    config_path.write_text(json.dumps({
        "vocab_size": 256,
        "block_size": 8,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "dropout": 0.0,
        "seed": 17,
        "learning_rate": 0.001,
        "batch_size": 2,
        "validation_fraction": 0.2,
    }), encoding="utf-8")
    gate_path = tmp_path / "aaia-gate.json"
    gate = build_learning_gate_report([{
        "candidate_id": "synthetic-smoke-corpus",
        "kind": "traditional_training_data",
        "evidence": {
            "source_and_version": "synthetic test fixture",
            "content_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
            "provenance": "created inside the automated test",
            "permission_basis": "original synthetic fixture",
            "privacy_review": "passed",
            "safety_review": "passed",
            "quality_review": "passed",
            "human_review": "approved",
            "evaluation_plan": "automated smoke test only",
        },
    }])
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint.pt"
    experiment_path = tmp_path / "experiment.json"

    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--config", str(config_path),
        "--data", str(corpus),
        "--aaia-gate-report", str(gate_path),
        "--steps", "2",
        "--batch-size", "2",
        "--eval-interval", "1",
        "--eval-batches", "1",
        "--checkpoint", str(checkpoint_path),
        "--experiment", str(experiment_path),
    ])
    train.main()

    assert checkpoint_path.is_file()
    assert experiment_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))

    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = AuroraTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = torch.tensor([[65, 85, 82]], dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(prompt)
        generated = model.generate(prompt, max_new_tokens=2, top_k=4)

    raw_tokens = torch.tensor(ByteTokenizer().encode(corpus.read_text(encoding="utf-8")), dtype=torch.long)
    train_tokens, validation_tokens = split_tokens(raw_tokens, 0.2, config.block_size)
    reloaded_metrics = train.estimate_loss(
        model, train_tokens, validation_tokens, 2, config.block_size,
        torch.device("cpu"), batches=1,
    )

    assert logits.shape == (1, 3, config.vocab_size)
    assert torch.isfinite(torch.tensor(reloaded_metrics["validation"]))
    assert generated.shape == (1, 5)
    assert checkpoint["steps"] == 2
    assert checkpoint["seed"] == 17
    assert checkpoint["training_data_sha256"] == experiment["data_sha256"]
    assert checkpoint["dataset_audit"]["utf8_valid"] is True
    assert experiment["dataset_audit"]["sha256"] == experiment["data_sha256"]
    assert len(experiment["metrics_history"]) == 2
    assert all(
        torch.isfinite(torch.tensor(record["validation"])).item()
        for record in experiment["metrics_history"]
    )


def test_seed_reproduces_initial_weights_and_batch_sampling():
    config = ModelConfig(block_size=8, d_model=8, n_heads=2, n_layers=1, dropout=0.0)
    torch.manual_seed(123)
    first = AuroraTransformer(config)
    torch.manual_seed(123)
    second = AuroraTransformer(config)
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)

    tokens = torch.arange(100, dtype=torch.long)
    torch.manual_seed(456)
    first_batch = train.get_batch(tokens, 2, 8, torch.device("cpu"))
    torch.manual_seed(456)
    second_batch = train.get_batch(tokens, 2, 8, torch.device("cpu"))
    torch.testing.assert_close(first_batch[0], second_batch[0], rtol=0, atol=0)
    torch.testing.assert_close(first_batch[1], second_batch[1], rtol=0, atol=0)


def test_training_strict_provenance_gate_rejects_missing_fields(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small synthetic corpus. " * 30, encoding="utf-8")
    gate_path = tmp_path / "aaia-gate.json"
    gate = build_learning_gate_report([{
        "candidate_id": "provenance-test-corpus",
        "kind": "traditional_training_data",
        "evidence": {
            "source_and_version": "synthetic test fixture",
            "content_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
            "provenance": "created inside the automated test",
            "permission_basis": "original synthetic fixture",
            "privacy_review": "passed",
            "safety_review": "passed",
            "quality_review": "passed",
            "human_review": "approved",
            "evaluation_plan": "automated smoke test only",
        },
    }])
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--data", str(corpus),
        "--aaia-gate-report", str(gate_path),
        "--require-complete-provenance",
        "--checkpoint", str(tmp_path / "must-not-exist.pt"),
        "--experiment", str(tmp_path / "must-not-exist.json"),
    ])

    with pytest.raises(SystemExit) as error:
        train.main()

    assert error.value.code == 2
    assert not (tmp_path / "must-not-exist.pt").exists()
    assert not (tmp_path / "must-not-exist.json").exists()
