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
