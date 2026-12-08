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
            "sample_id": "s1", "source_id": "huggingface:org/data@" + "a"*40,
            "modality": "text", "artifact_ref": "sample.txt", "media_type": "text/plain",
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "metadata": {"source_lane": "text_language"},
        }],
        "training_approved": False,
    }), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{"lane":"text_language","candidate_count":4,"training_candidate_count":2}]}), encoding="utf-8")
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
    manifest.write_text(json.dumps({"purpose":"aurora_multimodal_candidate_staging","records":[{
        "sample_id":"s1","source_id":"source","modality":"text","artifact_ref":"sample.txt",
        "media_type":"text/plain","content_sha256":hashlib.sha256(b"original").hexdigest(),
        "metadata":{"source_lane":"text_language"},
    }]}), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes":[]}), encoding="utf-8")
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
    manifest.write_text(json.dumps({"purpose":"aurora_multimodal_candidate_staging","records":[{
        "sample_id":"symlink-sample","source_id":"source","modality":"text","artifact_ref":"linked.txt",
        "media_type":"text/plain","content_sha256":hashlib.sha256(b"outside").hexdigest(),
        "metadata":{"source_lane":"text_language"},
    }]}), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes":[]}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["invalid_samples"][0]["reason"] == "artifact_missing_or_outside_staging_root"

def test_readiness_reports_native_audio_and_video_separately_from_text_metadata(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    audio = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 12
    video = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 20
    text = b"caption only"
    records = []
    for sample_id, raw, modality, media_type, lane in [
        ("a", audio, "audio", "audio/wav", "audio_speech"),
        ("v", video, "video", "video/mp4", "video_motion"),
        ("t", text, "text", "text/plain", "video_motion"),
    ]:
        name = sample_id + ".bin"
        (staging / name).write_bytes(raw)
        records.append({"sample_id":sample_id,"source_id":"source","modality":modality,
            "artifact_ref":name,"media_type":media_type,"content_sha256":hashlib.sha256(raw).hexdigest(),
            "metadata":{"source_lane":lane}})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"purpose":"aurora_multimodal_candidate_staging","records":records}), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes":[]}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["native_media_counts"] == {"audio":1,"video":1}
    lanes = {item["lane"]:item for item in report["lane_coverage"]}
    assert lanes["audio_speech"]["native_media_payloads_staged"] == 1
    assert lanes["video_motion"]["native_media_payloads_staged"] == 1
    assert lanes["video_motion"]["payload_samples_staged"] == 2



def test_readiness_counts_native_pdf_documents_and_checks_signature(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    raw = b"%PDF-1.7\\n1 0 obj<</Type/Catalog>>endobj\\n%%EOF"
    (staging / "paper.pdf").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"purpose":"aurora_multimodal_candidate_staging","records":[{
        "sample_id":"paper","source_id":"source","modality":"documents","artifact_ref":"paper.pdf",
        "media_type":"application/pdf","content_sha256":hashlib.sha256(raw).hexdigest(),
        "metadata":{"source_lane":"documents"},
    }]}), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes":[]}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["native_media_counts"] == {"documents": 1}
    assert report["decoder_supported_counts"]["documents"] == 1
    assert report["invalid_samples"] == []

def test_readiness_rejects_media_type_without_matching_container_signature(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    raw = b"caption text, not an MP4 file"
    (staging / "fake.bin").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"purpose":"aurora_multimodal_candidate_staging","records":[{
        "sample_id":"fake-video","source_id":"source","modality":"video","artifact_ref":"fake.bin",
        "media_type":"video/mp4","content_sha256":hashlib.sha256(raw).hexdigest(),
        "metadata":{"source_lane":"video_motion"},
    }]}), encoding="utf-8")
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes":[]}), encoding="utf-8")
    report = audit_multimodal_readiness(manifest, staging, discovery)
    assert report["verified_payload_samples"] == 0
    assert report["native_media_counts"] == {}
    assert report["invalid_samples"][0]["reason"] == "native_media_signature_mismatch"
    assert report["gates"]["payload_integrity"] == "blocked"
