import pytest
from aurora.tokenizer_research import (benchmark_byte_tokenizer, benchmark_byte_tokenizer_by_language, train_sentencepiece)

def test_byte_tokenizer_metrics_cover_multilingual_scripts_and_emoji():
    texts = ["Hello world", "ગુજરાતી ભાષા", "العربية", "日本語", "हिन्दी", "🌍"]
    report = benchmark_byte_tokenizer(texts)
    assert report["tokenizer"] == "byte-v1"
    assert report["sample_count"] == len(texts)
    assert report["token_count"] == report["utf8_bytes"]
    assert report["bytes_per_token"] == 1.0
    assert report["all_samples_round_trip_exactly"] is True

def test_benchmark_rejects_empty_or_non_string_input():
    with pytest.raises(ValueError):
        benchmark_byte_tokenizer([])
    with pytest.raises(TypeError):
        benchmark_byte_tokenizer(["valid", 42])

def test_sentencepiece_training_validates_settings_and_requires_rights_manifest(tmp_path):
    with pytest.raises(ValueError, match="at least 300"):
        train_sentencepiece("missing-manifest.json", tmp_path, "missing-rights.json",
                            tmp_path / "bad", vocab_size=100)
    with pytest.raises(ValueError, match="Cannot read corpus manifest"):
        train_sentencepiece("missing-manifest.json", tmp_path, "missing-rights.json",
                            tmp_path / "bad")


def test_language_metrics_are_reported_separately():
    reports = benchmark_byte_tokenizer_by_language({
        "en": ["Hello world"],
        "yo": ["Ẹ káàbọ̀"],
        "ja": ["こんにちは"],
    })
    assert set(reports) == {"en", "yo", "ja"}
    assert reports["en"]["bytes_per_token"] == 1.0
    assert reports["yo"]["utf8_bytes"] > reports["yo"]["unicode_characters"]


def test_bounded_utf8_prefix_trims_only_partial_trailing_codepoint():
    from scripts.benchmark_tokenizers import _decode_bounded_utf8

    assert _decode_bounded_utf8("Yorùbá".encode("utf-8")) == "Yorùbá"
    assert _decode_bounded_utf8("Yorùbá".encode("utf-8")[:-1]) == "Yorùb"
    with pytest.raises(UnicodeDecodeError):
        _decode_bounded_utf8(b"valid\xffinvalid")


def test_jsonl_cli_emits_per_language_report(tmp_path, monkeypatch):
    import json
    import sys
    from scripts.benchmark_tokenizers import main

    source = tmp_path / "samples.jsonl"
    source.write_text(
        '{"language":"en","text":"Hello world"}\n'
        '{"language":"yo","text":"Ẹ káàbọ̀"}\n',
        encoding="utf-8",
    )
    output = tmp_path / "tokenizer-report.json"
    monkeypatch.setattr(sys, "argv", [
        "benchmark_tokenizers", "--input", str(source), "--jsonl",
        "--output", str(output),
    ])
    assert main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["per_language_byte_v1"]) == {"en", "yo"}
    assert report["tokenizer_migration_authorized"] is False



def test_sentencepiece_training_writes_hash_bound_train_split_receipt(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    import types

    from aurora.tokenizer_research import train_sentencepiece

    root = tmp_path / "corpus"
    root.mkdir()
    rows = []
    for split, sample_id, source_id, content in (
        ("train", "train-1", "source-train", "approved training text"),
        ("validation", "validation-1", "source-validation", "validation text"),
        ("test", "test-1", "source-test", "test text"),
    ):
        raw = content.encode("utf-8")
        (root / f"{sample_id}.txt").write_bytes(raw)
        rows.append({
            "sample_id": sample_id,
            "source_id": source_id,
            "split": split,
            "path": f"{sample_id}.txt",
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "content_origin": "externally_authored",
            "chatgpt_generated": False,
            "training_use": "model_training",
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "purpose": "aurora_text_model_training",
        "corpus_status": "rights_cleared_candidate_corpus",
        "samples": rows,
    }), encoding="utf-8")

    train_row = rows[0]
    rights = tmp_path / "rights.json"
    rights.write_text(json.dumps({
        "schema_version": 1,
        "purpose": "aurora_model_training",
        "clearances": [{
            "sample_id": train_row["sample_id"],
            "source_id": train_row["source_id"],
            "content_sha256": train_row["content_sha256"],
            "status": "approved_for_model_training",
            "scope": "model_training",
            "permission_basis": "test fixture",
            "rights_holder_or_authority": "test authority",
            "license_or_permission_reference": "test permission",
            "reviewed_by": "test reviewer",
            "reviewed_at": "2026-12-07",
            "evidence_urls": ["https://example.org/permission"],
        }],
    }), encoding="utf-8")

    def fake_train(**kwargs):
        prefix = kwargs["model_prefix"]
        Path(prefix + ".model").write_bytes(b"fake sentencepiece model")
        Path(prefix + ".vocab").write_text("fake vocab", encoding="utf-8")

    from pathlib import Path
    fake_spm = types.SimpleNamespace(SentencePieceTrainer=types.SimpleNamespace(train=fake_train))
    monkeypatch.setitem(sys.modules, "sentencepiece", fake_spm)

    result = train_sentencepiece(
        manifest, root, rights, tmp_path / "tokenizer" / "aurora",
        vocab_size=320, receipt_path=tmp_path / "receipt.json",
    )
    receipt = json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8"))
    assert result["training_sample_count"] == 1
    assert receipt["training_split_only"] is True
    assert [item["sample_id"] for item in receipt["training_samples"]] == ["train-1"]
    assert receipt["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert receipt["rights_report_sha256"] == hashlib.sha256(rights.read_bytes()).hexdigest()
    assert receipt["model_sha256"] == hashlib.sha256(Path(result["model"]).read_bytes()).hexdigest()
    assert receipt["tokenizer_migration_authorized"] is False
    from aurora.text_pretraining import load_corpus
    from aurora.tokenizer_research import verify_tokenizer_training_receipt
    samples, _ = load_corpus(manifest, root)
    verified = verify_tokenizer_training_receipt(
        samples, manifest_path=manifest, rights_report_path=rights,
        model_path=result["model"], receipt_path=tmp_path / "receipt.json",
    )
    assert verified["status"] == "tokenizer_provenance_verified"
    assert verified["training_sample_count"] == 1
