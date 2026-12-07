import hashlib
import json

import pytest

from aurora.multimodal_contracts import (
    MultimodalManifestError,
    validate_multimodal_manifest,
)


def _write_case(tmp_path, *, modality="hyperspectral_imaging", governance=None, payload=b"sample"):
    root = tmp_path / "payloads"
    root.mkdir()
    (root / "asset.bin").write_bytes(payload)
    segment = {
        "modality": modality,
        "media_type": "application/octet-stream",
        "encoding": "raw-test-fixture",
        "payload_path": "asset.bin",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
        "timestamp_seconds": 1.25,
        "duration_seconds": 0.5,
        "units": "arbitrary",
        "alignment_group": "pair-1",
        "alignment_confidence": 0.9,
        "governance": governance or {
            "rights": "cleared_for_specific_use",
            "privacy": "public_non_personal",
            "safety": "approved",
            "training_eligibility": "approved",
            "permission_receipt_id": "receipt-test-001",
        },
    }
    manifest = {
        "schema_version": 1,
        "manifest_type": "aurora_multimodal_training",
        "samples": [{
            "sample_id": "sample-001",
            "source_id": "source-001",
            "split": "train",
            "segments": [segment],
        }],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, root, manifest


def test_accepts_new_unlisted_modality_and_verifies_payload(tmp_path):
    path, root, _ = _write_case(tmp_path)
    result = validate_multimodal_manifest(path, root)
    assert result["status"] == "validated_metadata_and_payload_integrity"
    assert result["modality_counts"] == {"hyperspectral_imaging": 1}
    assert result["semantic_alignment_verified"] is False
    assert result["verified_payload_bytes"] == len(b"sample")


def test_rejects_payload_hash_mismatch(tmp_path):
    path, root, manifest = _write_case(tmp_path)
    manifest["samples"][0]["segments"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MultimodalManifestError, match="SHA-256 mismatch"):
        validate_multimodal_manifest(path, root)


def test_rejects_unapproved_training_rights(tmp_path):
    bad = {
        "rights": "pending", "privacy": "public_non_personal",
        "safety": "approved", "training_eligibility": "approved",
        "permission_receipt_id": "receipt-test-001",
    }
    path, root, _ = _write_case(tmp_path, governance=bad)
    with pytest.raises(MultimodalManifestError, match="rights"):
        validate_multimodal_manifest(path, root)


def test_rejects_path_traversal(tmp_path):
    path, root, manifest = _write_case(tmp_path)
    manifest["samples"][0]["segments"][0]["payload_path"] = "../secret.bin"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MultimodalManifestError, match="Unsafe relative"):
        validate_multimodal_manifest(path, root)


def test_rejects_duplicate_sample_ids(tmp_path):
    path, root, manifest = _write_case(tmp_path)
    manifest["samples"].append(manifest["samples"][0])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MultimodalManifestError, match="Duplicate sample_id"):
        validate_multimodal_manifest(path, root)


def test_rejects_alignment_confidence_without_group(tmp_path):
    path, root, manifest = _write_case(tmp_path)
    segment = manifest["samples"][0]["segments"][0]
    segment["alignment_group"] = None
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MultimodalManifestError, match="requires alignment_group"):
        validate_multimodal_manifest(path, root)



def test_rejects_source_leakage_across_splits(tmp_path):
    path, root, manifest = _write_case(tmp_path)
    second = json.loads(json.dumps(manifest["samples"][0]))
    second["sample_id"] = "sample-002"
    second["split"] = "test"
    manifest["samples"].append(second)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(MultimodalManifestError, match="source isolation"):
        validate_multimodal_manifest(path, root)
