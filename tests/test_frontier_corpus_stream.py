import json
import sys
import types

import pytest

from aurora import frontier_corpus_stream as stream


def test_safe_value_redacts_secrets_and_omits_binary():
    value = stream._safe_value({
        "api_key": "private",
        "caption": "hello",
        "audio": b"binary-audio",
    })
    assert value["api_key"] == "[REDACTED]"
    assert value["caption"] == "hello"
    assert value["audio"]["_aurora_binary_omitted"] is True


def test_streams_all_configured_sources_with_provenance(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/reasoning", "family": "reasoning", "modalities": ["text"]},
        {"path": "org/audio", "family": "audio_speech_music", "modalities": ["audio", "text"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(stream, "_load_stream", lambda source: iter([
        {"text": "sample", "api_key": "hidden"}
    ]))
    report = stream.stream_frontier_corpus(config, tmp_path / "out", max_rows_per_source=2)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert report["sources_staged"] == 2
    assert report["rows_staged"] == 2
    assert manifest["records"][1]["family"] == "audio_speech_music"
    assert manifest["records"][0]["source_context"]["rights_status"] == "pending"
    assert manifest["training_approved"] is False


def test_stream_limits_are_bounded(tmp_path):
    config = tmp_path / "sources.json"
    config.write_text('{"streaming_sources": []}', encoding="utf-8")
    with pytest.raises(stream.FrontierStreamError):
        stream.stream_frontier_corpus(config, tmp_path / "out", max_rows_per_source=100001)
