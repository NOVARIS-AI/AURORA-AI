"""Tests for the first-training preflight gate."""

import json

from scripts.prepare_training import prepare_training_report


def test_preflight_blocks_missing_provenance_and_rights_review(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small original corpus for readiness testing. " * 100, encoding="utf-8")
    report = prepare_training_report(corpus)

    assert report["status"] == "blocked"
    assert report["training_started"] is False
    assert report["split"]["train_tokens"] > 0
    assert report["split"]["validation_tokens"] > 0
    assert len(report["blocking_reasons"]) == 2


def test_preflight_ready_only_after_explicit_provenance_and_rights_confirmation(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small original corpus for readiness testing. " * 100, encoding="utf-8")
    report = prepare_training_report(
        corpus,
        source="Example publisher",
        license_name="CC0-1.0",
        permission_basis="Original terms reviewed for this intended use",
        rights_review_confirmed=True,
    )

    assert report["status"] == "ready_for_training_experiment"
    assert report["rights_review"]["automated_legal_verification"] is False
    assert report["training_started"] is False


def test_preflight_blocks_corpus_too_short_for_configured_context(tmp_path):
    corpus = tmp_path / "short.txt"
    corpus.write_text("tiny", encoding="utf-8")
    config = tmp_path / "small.json"
    config.write_text(json.dumps({
        "vocab_size": 256,
        "block_size": 128,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 4,
        "dropout": 0.1,
    }), encoding="utf-8")

    report = prepare_training_report(corpus, config_path=config)
    assert report["status"] == "blocked"
    assert report["split"] is None
    assert any("too short" in reason for reason in report["blocking_reasons"])
