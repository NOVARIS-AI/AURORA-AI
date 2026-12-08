import json
from pathlib import Path
import pytest
from aurora.s1_readiness import S1ReadinessError, audit_s1_readiness

ROOT = Path(__file__).resolve().parents[1]

def _inputs(tmp_path):
    shard = tmp_path / "shards" / "text.jsonl"
    shard.parent.mkdir()
    row = {"id": "sample-1", "lane": "text_language", "modality": "text",
        "text": "Ẹ káàbọ̀ AURORA 🌍", "media_paths": [],
        "metadata": {"source_repo": "example/source", "source_revision": "a" * 40,
                     "training_status": "not_approved"}}
    shard.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest = tmp_path / "aurora_s1_manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "lanes": [
        {"lane": "text_language", "shard_path": "shards/text.jsonl"}]}), encoding="utf-8")
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"schema_version": 2, "status": "review_pending",
        "training_authorized": False, "catalogue_sources": [
            {"review_status": "pending", "training_eligible": False}],
        "sources": [{"review_status": "pending", "training_eligible": False}]}), encoding="utf-8")
    return manifest, ledger

def test_s1_audit_checks_registry_shards_and_multilingual_byte_roundtrip(tmp_path):
    manifest, ledger = _inputs(tmp_path)
    report = audit_s1_readiness(ROOT / "configs/aurora-s1-master-dataset-registry.json",
                               manifest, tmp_path, ledger)
    assert report["status"] == "blocked"
    assert report["registry"]["capability_lane_count"] == 20
    assert report["registry"]["master_directory_candidate_count"] == 45
    assert report["staged_corpus"]["sample_count"] == 1
    assert report["tokenizer"]["round_trip_exact"] is True
    assert report["tokenizer"]["token_count"] == report["tokenizer"]["utf8_bytes"]
    assert report["training_authorized"] is False
    assert "exact_sample_training_rights_receipts_not_verified_by_this_audit" in report["blockers"]

def test_s1_audit_rejects_path_traversal(tmp_path):
    manifest, ledger = _inputs(tmp_path)
    data = json.loads(manifest.read_text())
    data["lanes"][0]["shard_path"] = "../outside.jsonl"
    manifest.write_text(json.dumps(data))
    with pytest.raises(S1ReadinessError, match="escapes"):
        audit_s1_readiness(ROOT / "configs/aurora-s1-master-dataset-registry.json",
                           manifest, tmp_path, ledger)

def test_s1_audit_rejects_duplicate_sample_ids(tmp_path):
    manifest, ledger = _inputs(tmp_path)
    shard = tmp_path / "shards" / "text.jsonl"
    row = json.loads(shard.read_text())
    shard.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(S1ReadinessError, match="duplicate sample ID"):
        audit_s1_readiness(ROOT / "configs/aurora-s1-master-dataset-registry.json",
                           manifest, tmp_path, ledger)

def test_s1_audit_flags_unpinned_source_revision(tmp_path):
    manifest, ledger = _inputs(tmp_path)
    shard = tmp_path / "shards" / "text.jsonl"
    row = json.loads(shard.read_text())
    row["metadata"]["source_revision"] = "main"
    shard.write_text(json.dumps(row) + "\n")
    report = audit_s1_readiness(ROOT / "configs/aurora-s1-master-dataset-registry.json",
                               manifest, tmp_path, ledger)
    assert "source_revisions_not_immutable" in report["blockers"]
    assert report["issues"][0]["code"] == "source_revision_not_immutable"


def test_s1_audit_verifies_materialized_media_payload_hash(tmp_path):
    manifest, ledger = _inputs(tmp_path)
    media = tmp_path / "media" / "text_language" / "sample.bin"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"verified payload")
    shard = tmp_path / "shards" / "text.jsonl"
    row = json.loads(shard.read_text())
    import hashlib
    row["media_paths"] = [{
        "reference": "media/text_language/sample.bin",
        "reference_root": "s1_corpus",
        "reference_type": "materialized_staged_payload",
        "sha256": hashlib.sha256(b"verified payload").hexdigest(),
        "bytes": len(b"verified payload"),
    }]
    shard.write_text(json.dumps(row) + "\\n")
    report = audit_s1_readiness(ROOT / "configs/aurora-s1-master-dataset-registry.json",
                               manifest, tmp_path, ledger)
    assert report["staged_corpus"]["materialized_media_reference_count"] == 1
    assert report["staged_corpus"]["verified_media_payload_bytes"] == len(b"verified payload")
    assert not any(issue["code"] == "media_payload_hash_mismatch" for issue in report["issues"])


def test_s1_audit_flags_tampered_materialized_media_payload(tmp_path):
    manifest, ledger = _inputs(tmp_path)
    media = tmp_path / "media" / "sample.bin"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"tampered")
    shard = tmp_path / "shards" / "text.jsonl"
    row = json.loads(shard.read_text())
    row["media_paths"] = [{
        "reference": "media/sample.bin",
        "reference_root": "s1_corpus",
        "sha256": "0" * 64,
    }]
    shard.write_text(json.dumps(row) + "\\n")
    report = audit_s1_readiness(ROOT / "configs/aurora-s1-master-dataset-registry.json",
                               manifest, tmp_path, ledger)
    assert any(issue["code"] == "media_payload_hash_mismatch" for issue in report["issues"])
    assert "staged_corpus_integrity_issues" in report["blockers"]
