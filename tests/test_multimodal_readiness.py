from __future__ import annotations

import hashlib
import json

from aurora.multimodal_readiness import audit_multimodal_readiness


def test_readiness_audit_verifies_payload_and_keeps_training_blocked(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    raw = b"AURORA staged source text."
    (staging / "sample.txt").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "purpose": "aurora_multimodal_candidate_staging",
        "records": [{
            "sample_id": "s1",
            "source_id": "huggingface:org/data@" + "a" * 40,
            "modality": "text",
            "artifact_ref": "sample.txt",
            "media_type": "text/plain",
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "metadata": {"source_lane": "text_language"},
        }],
        "training_approved": False,
    }), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "text_language",
        "candidate_count": 4,
        "training_candidate_count": 2,
    }]}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["candidate_samples"] == 1
    assert report["verified_payload_samples"] == 1
    assert report["modality_counts"] == {"text": 1}
    assert report["lane_coverage"][0]["hub_candidates"] == 4
    assert report["gates"]["payload_integrity"] == "passed"
    assert report["training_ready"] is False
    assert report["training_authorized"] is False


def test_readiness_audit_detects_payload_hash_mismatch(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "sample.txt").write_bytes(b"changed")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "purpose": "aurora_multimodal_candidate_staging",
        "records": [{
            "sample_id": "s1", "source_id": "source", "modality": "text",
            "artifact_ref": "sample.txt", "media_type": "text/plain",
            "content_sha256": hashlib.sha256(b"original").hexdigest(),
            "metadata": {"source_lane": "text_language"},
        }],
    }), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": []}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["verified_payload_samples"] == 0
    assert report["invalid_samples"][0]["reason"] == "sha256_mismatch"
    assert report["gates"]["payload_integrity"] == "blocked"



def test_readiness_audit_rejects_symlinked_artifacts(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside")
    (staging / "linked.txt").symlink_to(outside)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "purpose": "aurora_multimodal_candidate_staging",
        "records": [{
            "sample_id": "symlink-sample", "source_id": "source",
            "modality": "text", "artifact_ref": "linked.txt",
            "media_type": "text/plain",
            "content_sha256": hashlib.sha256(b"outside").hexdigest(),
            "metadata": {"source_lane": "text_language"},
        }],
    }), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": []}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["invalid_samples"][0]["reason"] == "artifact_missing_or_outside_staging_root"
