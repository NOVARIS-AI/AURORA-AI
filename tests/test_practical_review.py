from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aurora.practical_review import REQUIRED_CHECKS, verify_quality_review


def write_corpus(root: Path) -> None:
    root.mkdir()
    for name, prompt in (
        ("train.jsonl", "Explain the solar system"),
        ("validation.jsonl", "Describe the water cycle"),
        ("test.jsonl", "Why do seasons change"),
    ):
        (root / name).write_text(json.dumps({"messages": [{"role": "user", "content": prompt}]}) + "\n", encoding="utf-8")


def write_report(root: Path) -> None:
    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("train.jsonl", "validation.jsonl", "test.jsonl")
    }
    report = {
        "pipeline": "aurora_practical_conversation_quality_v1",
        "training_authorized": False,
        "training_eligibility_granted": False,
        "corpus_sha256": hashes,
    }
    (root / "practical_quality_report.json").write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")


def write_review(root: Path, disposition: str = "accepted") -> None:
    report_path = root / "practical_quality_report.json"
    review = {
        "schema_version": 1,
        "reviewed_by": "human-reviewer",
        "reviewed_at": "2026-12-12T12:00:00+01:00",
        "disposition": disposition,
        "reviewed_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "reviewed_corpus_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("train.jsonl", "validation.jsonl", "test.jsonl")
        },
        "checks": {name: True for name in REQUIRED_CHECKS},
    }
    (root / "practical_quality_review.json").write_text(json.dumps(review, sort_keys=True) + "\n", encoding="utf-8")


def test_missing_quality_report_or_human_review_blocks(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    with pytest.raises(ValueError, match="Missing Practical quality report"):
        verify_quality_review(data)
    write_report(data)
    with pytest.raises(ValueError, match="Missing human quality review"):
        verify_quality_review(data)


def test_accepted_review_is_bound_to_exact_report_and_corpus(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    write_report(data)
    write_review(data)
    result = verify_quality_review(data)
    assert result["review_status"] == "accepted"
    assert result["training_authorized"] is False


def test_stale_report_or_changed_corpus_blocks(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    write_report(data)
    write_review(data)
    (data / "train.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Quality report is stale"):
        verify_quality_review(data)


def test_wrong_report_fingerprint_blocks(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    write_report(data)
    write_review(data)
    (data / "practical_quality_report.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported Practical quality report"):
        verify_quality_review(data)


def test_rejected_review_blocks(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    write_report(data)
    write_review(data, disposition="needs_changes")
    with pytest.raises(ValueError, match="disposition"):
        verify_quality_review(data)


def test_missing_human_check_blocks(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    write_report(data)
    write_review(data)
    review_path = data / "practical_quality_review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["checks"]["privacy"] = False
    review_path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="required quality check"):
        verify_quality_review(data)


def test_quality_gate_never_grants_training_authorization(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_corpus(data)
    write_report(data)
    write_review(data)
    assert verify_quality_review(data)["training_authorized"] is False
