import json
import sys
from types import SimpleNamespace

from aurora.hf_corpus_builder import build_hf_candidate_corpus


def test_builder_streams_text_and_code_into_one_unapproved_candidate_pack(tmp_path, monkeypatch):
    calls = []

    def fake_load_dataset(**kwargs):
        calls.append(kwargs)
        if kwargs["path"] == "org/text":
            return iter([{"text": "An educational document."}, {"text": ""}])
        return iter([{"content": "def add(a, b): return a + b"}])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({
        "schema_version": 1, "target_tokens": 1400000000,
        "sources": [
            {"dataset_id": "org/text", "lane": "text_language", "text_fields": ["text"], "license_claim": None},
            {"dataset_id": "org/code", "lane": "code_software", "text_fields": ["content"], "license_claim": None}
        ]
    }))
    output = tmp_path / "candidate-pack"
    report = build_hf_candidate_corpus(config, output)
    manifest = json.loads((output / "candidate-manifest.json").read_text())
    assert report["documents_written"] == 2
    assert report["unique_payloads_by_lane"] == {"text_language": 1, "code_software": 1}
    assert manifest["training_authorized"] is False
    assert {row["lane"] for row in manifest["samples"]} == {"text_language", "code_software"}
    assert all(row["training_use"] == "candidate_only" for row in manifest["samples"])
    assert all((output / row["path"]).is_file() for row in manifest["samples"])
    assert all(call["streaming"] is True for call in calls)
    assert all("token" not in call for call in calls)


def test_builder_deduplicates_payload_but_preserves_cross_lane_provenance(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda **kwargs: iter([{"text": "same exact content"}])
    ))
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "sources": [
            {"dataset_id": "org/text", "lane": "text_language", "text_fields": ["text"]},
            {"dataset_id": "org/code", "lane": "code_software", "text_fields": ["text"]}
        ]
    }))
    output = tmp_path / "pack"
    report = build_hf_candidate_corpus(config, output)
    manifest = json.loads((output / "candidate-manifest.json").read_text())
    assert report["documents_written"] == 1
    assert report["cross_lane_duplicate_payloads"] == 1
    assert report["unique_payloads_by_lane"] == {"text_language": 1, "code_software": 1}
    assert report["duplicate_memberships_recorded"] == 1
    memberships = manifest["samples"][0]["source_memberships"]
    assert {(item["source_id"], item["lane"]) for item in memberships} == {
        ("org/text", "text_language"), ("org/code", "code_software")
    }
    sidecar = json.loads((output / manifest["samples"][0]["provenance_path"]).read_text())
    assert sidecar["source_memberships"] == memberships


def test_builder_enforces_text_code_lanes_and_text_payloads(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda **kwargs: iter([])))
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"schema_version": 1, "sources": [
        {"dataset_id": "org/image", "lane": "images_diagrams", "text_fields": ["text"]}
    ]}))
    try:
        build_hf_candidate_corpus(config, tmp_path / "pack")
    except ValueError as exc:
        assert "lane must be text_language or code_software" in str(exc)
    else:
        raise AssertionError("unsupported lane should fail closed")
