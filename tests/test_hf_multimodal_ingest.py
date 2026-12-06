import json

from aurora import hf_multimodal_ingest as ingest


def test_bounded_json_redacts_secret_fields_and_limits_values():
    value = ingest._bounded_json({
        "api_key": "do-not-store-this",
        "caption": "ok",
        "items": ["x" * 30_000],
    })
    assert value["api_key"] == "[REDACTED_FIELD]"
    assert value["caption"] == "ok"
    assert value["items"][0].endswith("[TRUNCATED]")


def test_ingests_real_rows_with_provenance_and_pending_rights(tmp_path, monkeypatch):
    candidate_path = tmp_path / "candidates.json"
    candidate_path.write_text(json.dumps({
        "candidates": [{
            "dataset_id": "org/demo",
            "inferred_modalities": ["audio", "speech"],
            "license_claimed_by_card": "cc-by-4.0",
        }]
    }), encoding="utf-8")

    monkeypatch.setattr(ingest, "_dataset_metadata", lambda dataset_id: {"id": dataset_id, "sha": "abc123"})
    monkeypatch.setattr(ingest, "_find_splits", lambda dataset_id: [{"config": "default", "split": "train"}])
    monkeypatch.setattr(ingest, "_fetch_rows", lambda *args: [{"sentence": "A sufficiently long example transcript.", "audio": {"path": "clip.wav"}}])
    monkeypatch.setattr(ingest, "validate_modality_record", lambda record: [])
    monkeypatch.setattr(ingest, "time", type("T", (), {"sleep": staticmethod(lambda _: None)}))

    report = ingest.ingest_multimodal_dataset_rows(candidate_path, output_dir=tmp_path / "out", pause_seconds=0)
    manifest = json.loads((tmp_path / "out" / "sample-manifest.json").read_text(encoding="utf-8"))
    assert report["samples_staged"] == 1
    assert manifest["records"][0]["source_context"]["candidate_modalities"] == ["audio", "speech"]
    assert manifest["records"][0]["source_context"]["rights_status"] == "pending"
    assert manifest["records"][0]["modality"] == "tables"
    assert report["policy"]["training_started"] is False


def test_rejects_unbounded_limits(tmp_path):
    candidate_path = tmp_path / "candidates.json"
    candidate_path.write_text('{"candidates": []}', encoding="utf-8")
    try:
        ingest.ingest_multimodal_dataset_rows(candidate_path, output_dir=tmp_path / "out", max_datasets=25)
    except ingest.MultimodalSourceIngestError:
        pass
    else:
        raise AssertionError("expected bounded limit validation")
