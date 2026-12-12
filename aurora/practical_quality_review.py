"""Fail-closed human review gate for Practical Track quality reports.

This gate binds a human decision to exact report and corpus hashes. It never
grants source rights or training authorization.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

SPLITS = ("train.jsonl", "validation.jsonl", "test.jsonl")
REQUIRED_CHECKS = (
    "answer_correctness",
    "relevance_and_instruction_following",
    "diversity_and_representativeness",
    "safety",
    "privacy",
    "source_and_rights_context",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_quality_review(
    data_dir: str | Path,
    report_path: str | Path,
    review_path: str | Path,
) -> dict[str, Any]:
    """Validate an explicit review record against the exact report and corpus."""
    root = Path(data_dir)
    report_file = Path(report_path)
    review_file = Path(review_path)
    errors: list[str] = []
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read quality report: {exc}") from exc
    try:
        review = json.loads(review_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read quality review record: {exc}") from exc

    if report.get("pipeline") != "aurora_practical_conversation_quality_v1":
        errors.append("Unexpected or missing quality-report pipeline.")
    expected_report_hash = sha256_file(report_file)
    current_corpus_hashes: dict[str, str] = {}
    for filename in SPLITS:
        path = root / filename
        if not path.is_file():
            errors.append(f"Missing corpus split: {filename}")
            continue
        current_corpus_hashes[filename] = sha256_file(path)
    if report.get("corpus_sha256") != current_corpus_hashes:
        errors.append("Quality report does not fingerprint the exact current corpus splits.")

    if review.get("schema_version") != 1:
        errors.append("Review record schema_version must be 1.")
    reviewer = review.get("reviewed_by")
    if not isinstance(reviewer, str) or not reviewer.strip():
        errors.append("Review record needs a non-empty reviewed_by value.")
    reviewed_at = review.get("reviewed_at")
    try:
        timestamp = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("timezone required")
    except (AttributeError, TypeError, ValueError):
        errors.append("reviewed_at must be an ISO-8601 timestamp with timezone.")
    if review.get("quality_report_sha256") != expected_report_hash:
        errors.append("Review record is not bound to this exact quality report.")
    if review.get("corpus_sha256") != current_corpus_hashes:
        errors.append("Review record is not bound to the exact current corpus splits.")
    if review.get("disposition") != "accepted":
        errors.append("Human quality-review disposition must be accepted.")
    checks = review.get("checks")
    if not isinstance(checks, dict):
        errors.append("Review record must include the required human-review checklist.")
    else:
        missing = [name for name in REQUIRED_CHECKS if checks.get(name) is not True]
        if missing:
            errors.append("Required review checks are incomplete: " + ", ".join(missing) + ".")
    if not isinstance(review.get("review_notes"), str) or not review["review_notes"].strip():
        errors.append("Review record needs non-empty review_notes.")
    if report.get("training_authorized") is not False:
        errors.append("Quality report must not claim training authorization.")

    return {
        "review_status": "passed" if not errors else "blocked",
        "quality_report_sha256": expected_report_hash,
        "corpus_sha256": current_corpus_hashes,
        "errors": sorted(set(errors)),
        "training_authorized": False,
        "training_eligibility_granted": False,
        "rights_audit_still_required": True,
    }
