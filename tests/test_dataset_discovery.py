import pytest
from aurora.dataset_discovery import DatasetDiscoveryError, _extract_text, _privacy_flags, _request_json

def test_extract_text_only_uses_known_text_fields():
    row = {"text": "A sufficiently long sample text for review.", "image": "should-not-be-included",
           "nested": {"question": "What is science?", "binary": "ignore"}}
    result = _extract_text(row)
    assert "A sufficiently long sample text" in result
    assert "What is science?" in result
    assert "should-not-be-included" not in result

def test_privacy_patterns_quarantine_obvious_identifiers_and_secrets():
    assert "email_address_pattern" in _privacy_flags("Contact user@example.org for details")
    assert "possible_secret_or_credential" in _privacy_flags("api_key=abcdefghijklmnop")
    assert _privacy_flags("Ordinary educational text without identifiers") == []

def test_remote_fetch_rejects_non_huggingface_hosts():
    with pytest.raises(DatasetDiscoveryError, match="Hugging Face"):
        _request_json("https://example.org/api/datasets")

def test_remote_fetch_rejects_http():
    with pytest.raises(DatasetDiscoveryError, match="Hugging Face"):
        _request_json("http://huggingface.co/api/datasets")

def test_remote_fetch_rejects_embedded_credentials():
    with pytest.raises(DatasetDiscoveryError, match="Hugging Face"):
        _request_json("https://user:pass@huggingface.co/api/datasets")


def test_end_to_end_routes_bounded_sample_through_adipe_and_blocks_aaia(tmp_path, monkeypatch):
    import json
    from aurora import dataset_discovery as discovery

    catalog = {
        "datasets_and_archives": [{"id": "huggingface_hub"}]
    }
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")

    def fake_request(url, **kwargs):
        if url.startswith("https://huggingface.co/api/datasets?"):
            return [{"id": "example/teaching-set"}]
        if url == "https://huggingface.co/api/datasets/example/teaching-set":
            return {
                "id": "example/teaching-set", "sha": "abc123",
                "lastModified": "2026-12-01T00:00:00Z",
                "cardData": {"license": "cc-by-4.0", "language": ["en"]},
                "tags": ["text"],
            }
        if url.startswith("https://datasets-server.huggingface.co/splits?"):
            return {"splits": [{"config": "default", "split": "train"}]}
        if url.startswith("https://datasets-server.huggingface.co/rows?"):
            return {"rows": [{"row": {"text": "This is a sufficiently long educational sample about basic science and careful observation."}}]}
        raise AssertionError(url)

    monkeypatch.setattr(discovery, "_request_json", fake_request)
    monkeypatch.setattr(discovery.time, "sleep", lambda _seconds: None)
    report = discovery.discover_and_prepare_datasets(
        catalog_path, output_dir=tmp_path / "out", max_datasets=1,
        sample_rows_per_dataset=1, request_pause_seconds=0,
    )
    assert report["datasets_discovered"] == 1
    assert report["samples_staged"] == 1
    assert report["adipe_verified_unique"] == 1
    assert report["aaia_blocked"] == 1
    assert report["training_approved"] == 0
    assert report["training_started"] is False

    discovery_doc = json.loads((tmp_path / "out" / "dataset-discovery.json").read_text())
    assert discovery_doc["datasets"][0]["revision_or_version"] == "abc123"
    assert discovery_doc["policy"]["full_dataset_downloaded"] is False
    manifest = json.loads((tmp_path / "out" / "sample-manifest.json").read_text())
    assert manifest["records"][0]["source_context"]["claim_status"] == "unverified_observation"
    aaia = json.loads((tmp_path / "out" / "aaia-assessment.json").read_text())
    assert aaia["decisions"][0]["decision"] == "blocked_pending_automated_checks"
    assert aaia["decisions"][0]["may_change_model_weights"] is False

def test_dataset_discovery_import_does_not_require_torch():
    """The lightweight discovery job must not import the model runtime."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['torch'] = None; import aurora.dataset_discovery"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
