import json
from email.message import Message

import pytest

from aurora import media_materialization as media


class FakeResponse:
    status = 200
    def __init__(self, payload, mime):
        self.payload = payload
        self.headers = Message()
        self.headers["Content-Type"] = mime
        self.headers["Content-Length"] = str(len(payload))
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, amount=-1): return self.payload[:amount]


def _approved_record(url="https://cdn.example.org/image.jpg"):
    return {
        "sample_id": "sample-1",
        "source_context": {
            "dataset_id": "org/dataset",
            "rights_status": "approved",
            "privacy_status": "approved",
            "quality_status": "approved",
            "training_status": "approved",
        },
        "media_assets": [{"modality": "image", "reference_type": "remote_url", "reference": url}],
    }


def _mock_public_dns(monkeypatch):
    monkeypatch.setattr(media.socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))])


def test_media_materializer_requires_all_approval_gates(tmp_path, monkeypatch):
    record = _approved_record()
    record["source_context"]["privacy_status"] = "not_independently_reviewed"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}))
    monkeypatch.setattr(media.urllib.request, "build_opener", lambda *a: pytest.fail("network must not be opened"))
    report = media.materialize_media(manifest, tmp_path / "out", host_allowlist={"org/dataset": ["cdn.example.org"]})
    assert report["assets_attempted"] == 1
    assert report["assets_blocked_or_rejected"] == 1
    result = json.loads((tmp_path / "out" / "materialized_manifest.json").read_text())
    assert result["records"][0]["media_assets"][0]["materialization_status"] == "blocked_approval_gate"
    assert result["training_approved"] is False


def test_media_materializer_fetches_only_allowlisted_verified_image(tmp_path, monkeypatch):
    _mock_public_dns(monkeypatch)
    payload = b"\xff\xd8\xff" + b"safe-image-bytes"
    monkeypatch.setattr(media.urllib.request, "build_opener", lambda *a: type("Opener", (), {"open": lambda self, req, timeout: FakeResponse(payload, "image/jpeg")})())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [_approved_record()]}))
    report = media.materialize_media(manifest, tmp_path / "out", host_allowlist={"org/dataset": ["cdn.example.org"]})
    assert report["assets_materialized"] == 1
    output = json.loads((tmp_path / "out" / "materialized_manifest.json").read_text())
    asset = output["records"][0]["media_assets"][0]
    assert asset["materialization_status"] == "materialized"
    assert asset["sha256"]
    assert (tmp_path / "out" / asset["artifact_ref"]).read_bytes() == payload
    assert output["training_approved"] is False


def test_media_materializer_rejects_private_dns_and_unlisted_hosts(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [_approved_record()]}))
    monkeypatch.setattr(media.socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 443))])
    report = media.materialize_media(manifest, tmp_path / "out", host_allowlist={"org/dataset": ["cdn.example.org"]})
    assert report["assets_materialized"] == 0
    assert report["results"][0]["status"] == "rejected"


def test_media_materializer_enforces_byte_limits(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": []}))
    with pytest.raises(media.MediaMaterializationError):
        media.materialize_media(manifest, tmp_path / "out", host_allowlist={}, max_asset_bytes=0)
