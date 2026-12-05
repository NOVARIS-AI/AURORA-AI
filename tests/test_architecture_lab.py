import json
from pathlib import Path

import pytest

from scripts.architecture_lab import config_label, run_architecture_sweep


def test_config_label_is_safe_and_stable():
    assert config_label("configs/Research Small.json") == "research-small"
    with pytest.raises(ValueError):
        config_label("configs/!!!.json")


def test_sweep_rejects_identical_train_and_eval_data(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("same data " * 30, encoding="utf-8")
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps({
        "vocab_size": 256, "block_size": 8, "d_model": 16,
        "n_heads": 2, "n_layers": 1, "dropout": 0.0,
        "seed": 42, "learning_rate": 0.0003, "batch_size": 2,
        "steps": 2, "validation_fraction": 0.1,
        "eval_interval": 1, "eval_batches": 1
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="different content"):
        run_architecture_sweep(corpus, corpus, [config], output_dir=tmp_path / "out")


def test_sweep_requires_unique_config_labels(tmp_path):
    train = tmp_path / "train.txt"
    evaluation = tmp_path / "eval.txt"
    train.write_text("training corpus " * 20, encoding="utf-8")
    evaluation.write_text("held out corpus " * 20, encoding="utf-8")
    one = tmp_path / "one" / "same.json"
    two = tmp_path / "two" / "same.json"
    one.parent.mkdir()
    two.parent.mkdir()
    one.write_text("{}", encoding="utf-8")
    two.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unique stems"):
        run_architecture_sweep(train, evaluation, [one, two], output_dir=tmp_path / "out")



def test_sweep_requires_aaia_approval_for_exact_training_file(tmp_path):
    train = tmp_path / "train.txt"
    evaluation = tmp_path / "eval.txt"
    train.write_text("original training corpus " * 30, encoding="utf-8")
    evaluation.write_text("independent evaluation corpus " * 30, encoding="utf-8")
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps({
        "vocab_size": 256, "block_size": 8, "d_model": 16,
        "n_heads": 2, "n_layers": 1, "dropout": 0.0,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="AAIA learning-gate report is required"):
        run_architecture_sweep(train, evaluation, [config], output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()
