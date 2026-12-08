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
    assert manifest["records"][0]["source_context"]["rights_status"] == "not_established"
    assert manifest["training_approved"] is False


def test_stream_limits_are_bounded(tmp_path):
    config = tmp_path / "sources.json"
    config.write_text('{"streaming_sources": []}', encoding="utf-8")
    with pytest.raises(stream.FrontierStreamError):
        stream.stream_frontier_corpus(config, tmp_path / "out", max_rows_per_source=100001)


def test_disabled_catalogue_sources_are_not_attempted(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/disabled", "family": "tool_api_use", "enabled": False},
        {"path": "org/enabled", "family": "reasoning_verification"},
    ]}), encoding="utf-8")
    seen = []
    monkeypatch.setattr(stream, "_load_stream", lambda source: (seen.append(source["path"]) or iter([{"x": 1}])))
    report = stream.stream_frontier_corpus(config, tmp_path / "out")
    assert seen == ["org/enabled"]
    assert report["sources_disabled"] == 1
    assert report["sources_configured"] == 2


def test_global_row_limit_is_respected_across_sources(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/one", "family": "reasoning"},
        {"path": "org/two", "family": "vision"},
        {"path": "org/three", "family": "audio"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(
        stream, "_load_stream",
        lambda source: ({"row": i} for i in range(10)),
    )
    report = stream.stream_frontier_corpus(
        config, tmp_path / "out",
        max_rows_per_source=10,
        max_total_rows=12,
    )
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert report["rows_staged"] == 12
    assert report["row_limit"] == 12
    assert report["row_limit_reached"] is True
    assert [item["rows_staged"] for item in report["outcomes"]] == [4, 4, 4]
    assert len(manifest["records"]) == 12


def test_global_row_limit_must_be_positive_and_bounded(tmp_path):
    config = tmp_path / "sources.json"
    config.write_text('{"streaming_sources": []}', encoding="utf-8")
    with pytest.raises(stream.FrontierStreamError):
        stream.stream_frontier_corpus(config, tmp_path / "out", max_total_rows=0)
    with pytest.raises(stream.FrontierStreamError):
        stream.stream_frontier_corpus(config, tmp_path / "out", max_total_rows=1_000_001)



def test_round_robin_sampling_reports_family_and_modality_coverage(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/text", "family": "language", "modalities": ["text"]},
        {"path": "org/audio", "family": "speech", "modalities": ["audio", "text"]},
        {"path": "org/video", "family": "video", "modalities": ["video", "text"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(stream, "_load_stream", lambda source: ({"value": i} for i in range(20)))
    report = stream.stream_frontier_corpus(
        config, tmp_path / "out", max_rows_per_source=10, max_total_rows=9)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    counts = [item["rows_staged"] for item in report["outcomes"]]
    assert counts == [3, 3, 3]
    assert report["coverage"]["by_capability_family"] == {"language": 3, "speech": 3, "video": 3}
    assert report["coverage"]["by_modality"] == {"text": 9, "audio": 3, "video": 3}
    assert len(manifest["records"]) == 9


def test_load_stream_passes_dataset_config_and_pinned_revision(monkeypatch):
    captured = {}
    fake = types.ModuleType("datasets")
    def load_dataset(**kwargs):
        captured.update(kwargs)
        return iter([])
    fake.load_dataset = load_dataset
    hub = types.ModuleType("huggingface_hub")
    class Info:
        sha = "a" * 40
    class HfApi:
        def __init__(self, token=None):
            captured["hub_token"] = token
        def dataset_info(self, path, revision=None):
            captured["hub_lookup"] = (path, revision)
            return Info()
    hub.HfApi = HfApi
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    source = {"path": "facebook/voxpopuli", "config": "en", "split": "train"}
    list(stream._load_stream(source))
    assert captured["name"] == "en"
    assert captured["streaming"] is True
    assert captured["revision"] == "a" * 40
    assert source["_resolved_revision"] == "a" * 40
    assert captured["hub_lookup"] == ("facebook/voxpopuli", None)


def test_load_stream_fails_closed_when_revision_cannot_be_pinned(monkeypatch):
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda **kwargs: iter([])
    hub = types.ModuleType("huggingface_hub")
    class HfApi:
        def __init__(self, token=None): pass
        def dataset_info(self, path, revision=None):
            return types.SimpleNamespace(sha="not-a-commit")
    hub.HfApi = HfApi
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    with pytest.raises(stream.FrontierStreamError, match="immutable commit SHA"):
        stream._load_stream({"path": "org/dataset"})



def test_stream_iterators_are_closed_when_global_cap_is_reached(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/one", "family": "text", "modalities": ["text"]},
        {"path": "org/two", "family": "video", "modalities": ["video"]},
    ]}), encoding="utf-8")
    closed = []
    class ClosingIterator:
        def __init__(self):
            self.i = 0
        def __iter__(self):
            return self
        def __next__(self):
            self.i += 1
            return {"row": self.i}
        def close(self):
            closed.append(True)
    monkeypatch.setattr(stream, "_load_stream", lambda source: ClosingIterator())
    stream.stream_frontier_corpus(config, tmp_path / "out", max_rows_per_source=10, max_total_rows=2)
    assert len(closed) == 2



def test_media_references_are_linked_without_copying_binary_payloads():
    refs = stream._collect_media_references({
        "audio": {"path": "https://example.org/audio/sample.wav"},
        "video": {"bytes": b"video-bytes"},
        "image": {"path": "/runner/private/cache/image.png"},
        "caption": "A short caption",
    }, ["audio", "video", "image", "text"])
    by_type = {item["modality"]: item for item in refs}
    assert by_type["audio"]["reference_type"] == "remote_url"
    assert by_type["audio"]["reference"] == "https://example.org/audio/sample.wav"
    assert by_type["video"]["reference_type"] == "inline_payload_omitted"
    assert by_type["video"]["byte_length"] == len(b"video-bytes")
    assert by_type["image"]["reference_type"] == "local_path_omitted"
    assert by_type["image"]["reference"] is None
    assert all(item["modality"] != "text" for item in refs)


def test_declared_media_without_asset_is_explicitly_metadata_only():
    refs = stream._collect_media_references({"caption": "speech transcript"}, ["audio", "video"])
    assert {item["modality"]: item["reference_type"] for item in refs} == {"audio": "metadata_only", "video": "metadata_only"}


def test_stream_supports_non_overlapping_source_row_offsets(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/offset", "family": "reasoning", "modalities": ["text"], "row_offset": 2}
    ]}), encoding="utf-8")
    monkeypatch.setattr(stream, "_load_stream", lambda source: ({"row": i} for i in range(5)))
    report = stream.stream_frontier_corpus(
        config, tmp_path / "out", max_rows_per_source=2, max_total_rows=2
    )
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert report["outcomes"][0]["row_offset"] == 2
    assert [row["source_context"]["row_index"] for row in manifest["records"]] == [2, 3]
    assert [json.loads((tmp_path / "out" / row["artifact_ref"]).read_text())["row"] for row in manifest["records"]] == [2, 3]


def test_stream_rejects_invalid_source_row_offsets(tmp_path, monkeypatch):
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"streaming_sources": [
        {"path": "org/bad-offset", "row_offset": -1}
    ]}), encoding="utf-8")
    monkeypatch.setattr(stream, "_load_stream", lambda source: iter([{"row": 1}]))
    report = stream.stream_frontier_corpus(config, tmp_path / "out")
    assert report["outcomes"][0]["status"] == "source_error"
    assert "row_offset" in report["outcomes"][0]["error"]
