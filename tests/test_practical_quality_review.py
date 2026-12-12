from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aurora.practical_quality_review import REQUIRED_CHECKS, validate_quality_review


def write_corpus(root: Path) -> dict[str, str]:
    root.mkdir()
    hashes = {}
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        path = root / name
        path.write_text('{"messages":[]}\n', encoding="utf-8")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def write_inputs(tmp_path: Path):
    data = tmp_path / "data"
    hashes = write_corpus(data)
    report = tmp_path / "quality.json"
    report.write_text(json.dumps({
        "pipeline": "aurora_practical_conversation_quality_v1",
        "corpus_sha256": hashes,
        "training_authorized": False,
    }, sort_keys=True) + "\n", encoding="utf-8")
    review = tmp_path / "review.json"
    record = {
        "schema_version": 1,
        "reviewed_by": "reviewer@example.org",
        "reviewed_at": "2026-12-12T12:00:00+01:00",
        "quality_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "corpus_sha256": hashes,
        "disposition": "accepted",
        "checks": {name: True for name in REQUIRED_CHECKS},
        "review_notes": "Flagged rows were inspected and disposition documented.",
    }
    review.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    return data, report, review, record


def test_accepts_review_bound_to_exact_report_and_corpus(tmp_path: Path):
    data, report, review, _ = write_inputs(tmp_path)
    result = validate_quality_review(data, report, review)
    assert result["review_status"] == "passed"
    assert result["training_authorized"] is False
    assert result["rights_audit_still_required"] is True


def test_missing_review_fails_closed(tmp_path: Path):
    data, report, _, _ = write_inputs(tmp_path)
    result = validate_quality_review(data, report, tmp_path / "missing.json")
    assert result["review_status"] == "blocked"
    assert any("Cannot read quality review" in error for error in result["errors"])


def test_stale_corpus_fails_closed(tmp_path: Path):
    data, report, review, _ = write_inputs(tmp_path)
    (data / "train.jsonl").write_text('{"messages":[1]}\n', encoding="utf-8")
    result = validate_quality_review(data, report, review)
    assert result["review_status"] == "blocked"
    assert any("exact current corpus" in error for error in result["errors"])


def test_wrong_report_hash_fails_closed(tmp_path: Path):
    data, report, review, record = write_inputs(tmp_path)
    record["quality_report_sha256"] = "0" * 64
    review.write_text(json.dumps(record), encoding="utf-8")
    result = validate_quality_review(data, report, review)
    assert result["review_status"] == "blocked"
    assert any("exact quality report" in error for error in result["errors"])


def test_rejected_or_incomplete_human_review_fails_closed(tmp_path: Path):
    data, report, review, record = write_inputs(tmp_path)
    record["disposition"] = "needs_changes"
    record["checks"]["safety"] = False
    review.write_text(json.dumps(record), encoding="utf-8")
    result = validate_quality_review(data, report, review)
    assert result["review_status"] == "blocked"
    assert any("must be accepted" in error for error in result["errors"])
    assert any("safety" in error for error in result["errors"])


def test_review_gate_never_grants_training_authorization(tmp_path: Path):
    data, report, review, _ = write_inputs(tmp_path)
    result = validate_quality_review(data, report, review)
    assert result["training_authorized"] is False
    assert result["training_eligibility_granted"] is False
