import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aurora.training_rights_gate import TrainingRightsGateError, verify_training_rights


def _sample(tmp_path: Path):
    raw = b"original licensed sample bytes"
    path = tmp_path / "sample.txt"
    path.write_bytes(raw)
    return SimpleNamespace(
        sample_id="sample-1",
        source_id="source-1",
        content_sha256=hashlib.sha256(raw).hexdigest(),
        read_bytes=path.read_bytes,
    )


def _clearance(sample):
    return {
        "sample_id": sample.sample_id,
        "source_id": sample.source_id,
        "content_sha256": sample.content_sha256,
        "status": "approved_for_model_training",
        "scope": "model_training",
        "permission_basis": "explicit written training permission",
        "rights_holder_or_authority": "identified rights holder",
        "license_or_permission_reference": "permission-document-123",
        "reviewed_by": "authorised-rights-reviewer",
        "reviewed_at": "2026-12-06T00:00:00Z",
        "evidence_urls": ["https://example.org/permission"],
    }


def _write_report(path, sample, clearance=None):
    item = clearance if clearance is not None else _clearance(sample)
    path.write_text(json.dumps({
        "schema_version": 1,
        "purpose": "aurora_model_training",
        "clearances": [item],
    }), encoding="utf-8")


def test_exact_matching_rights_receipt_passes_but_does_not_certify_law(tmp_path):
    sample = _sample(tmp_path)
    report = tmp_path / "rights.json"
    _write_report(report, sample)
    result = verify_training_rights([sample], report)
    assert result["status"] == "rights_evidence_receipts_match_exact_training_samples"
    assert result["legal_clearance_certified"] is False
    assert result["issuer_authenticity_verified"] is False


@pytest.mark.parametrize("change", [
    {"status": "pending"},
    {"scope": "retrieval_only"},
    {"content_sha256": "0" * 64},
    {"source_id": "other-source"},
    {"evidence_urls": []},
])
def test_incomplete_or_mismatched_receipts_block(tmp_path, change):
    sample = _sample(tmp_path)
    clearance = _clearance(sample)
    clearance.update(change)
    report = tmp_path / "rights.json"
    _write_report(report, sample, clearance)
    with pytest.raises(TrainingRightsGateError):
        verify_training_rights([sample], report)


def test_missing_clearance_blocks(tmp_path):
    sample = _sample(tmp_path)
    report = tmp_path / "rights.json"
    report.write_text(json.dumps({
        "schema_version": 1,
        "purpose": "aurora_model_training",
        "clearances": [],
    }))
    with pytest.raises(TrainingRightsGateError):
        verify_training_rights([sample], report)


def test_changed_bytes_block_even_if_receipt_matches_old_hash(tmp_path):
    sample = _sample(tmp_path)
    report = tmp_path / "rights.json"
    _write_report(report, sample)
    (tmp_path / "sample.txt").write_bytes(b"changed")
    with pytest.raises(TrainingRightsGateError):
        verify_training_rights([sample], report)



def test_empty_training_set_is_rejected(tmp_path):
    report = tmp_path / "rights.json"
    report.write_text(json.dumps({
        "schema_version": 1,
        "purpose": "aurora_model_training",
        "clearances": [],
    }), encoding="utf-8")
    with pytest.raises(TrainingRightsGateError, match="empty"):
        verify_training_rights([], report)


@pytest.mark.parametrize("url", [
    "http://example.org/permission",
    "https://user:pass@example.org/permission",
    "https://example.org:bad/permission",
    "https://example.org/permission with spaces",
    "not-a-url",
])
def test_malformed_or_unsafe_evidence_urls_block(tmp_path, url):
    sample = _sample(tmp_path)
    clearance = _clearance(sample)
    clearance["evidence_urls"] = [url]
    report = tmp_path / "rights.json"
    _write_report(report, sample, clearance)
    with pytest.raises(TrainingRightsGateError):
        verify_training_rights([sample], report)


def test_duplicate_training_sample_ids_block(tmp_path):
    sample = _sample(tmp_path)
    report = tmp_path / "rights.json"
    _write_report(report, sample)
    with pytest.raises(TrainingRightsGateError, match="Duplicate training sample_id"):
        verify_training_rights([sample, sample], report)
