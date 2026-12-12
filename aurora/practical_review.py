"""Fail-closed human review gate for Practical Track quality reports."""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

SPLITS = ("train.jsonl", "validation.jsonl", "test.jsonl")
REQUIRED_CHECKS = (
    "factual_accuracy",
    "relevance",
    "instruction_following",
    "diversity",
    "safety",
    "privacy",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Missing {label}: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return value


def verify_quality_review(data_dir: str | Path) -> dict[str, Any]:
    """Verify that a human accepted this exact quality report and corpus revision."""
    root = Path(data_dir)
    report_path = root / "practical_quality_report.json"
    review_path = root / "practical_quality_review.json"
    report = _read_object(report_path, "Practical quality report")
    review = _read_object(review_path, "human quality review")
    if report.get("pipeline") != "aurora_practical_conversation_quality_v1":
        raise ValueError("Unsupported Practical quality report pipeline.")
    if report.get("training_authorized") is not False or report.get("training_eligibility_granted") is not False:
        raise ValueError("Quality report must not grant training authorization.")
    expected_splits = set(SPLITS)
    recorded_hashes = report.get("corpus_sha256")
    if not isinstance(recorded_hashes, dict) or set(recorded_hashes) != expected_splits:
        raise ValueError("Quality report must fingerprint all three corpus splits.")
    current_hashes = {}
    for filename in SPLITS:
        path = root / filename
        if not path.is_file():
            raise ValueError(f"Missing required corpus split: {filename}")
        current_hashes[filename] = sha256_file(path)
    if recorded_hashes != current_hashes:
        raise ValueError("Quality report is stale: corpus split hashes do not match.")
    report_hash = sha256_file(report_path)
    if review.get("schema_version") != 1:
        raise ValueError("Human review schema_version must be 1.")
    reviewer = review.get("reviewed_by")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Human review must identify reviewed_by.")
    reviewed_at = review.get("reviewed_at")
    if not isinstance(reviewed_at, str) or not reviewed_at.strip():
        raise ValueError("Human review must include reviewed_at.")
    try:
        try:
            datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        except ValueError:
            date.fromisoformat(reviewed_at)
    except ValueError as exc:
        raise ValueError("reviewed_at must be an ISO-8601 date or timestamp.") from exc
    if review.get("disposition") != "accepted":
        raise ValueError("Human quality review disposition must be 'accepted'.")
    if review.get("reviewed_report_sha256") != report_hash:
        raise ValueError("Human review references a different or stale quality report.")
    if review.get("reviewed_corpus_sha256") != current_hashes:
        raise ValueError("Human review references a different or stale corpus revision.")
    checks = review.get("checks")
    if not isinstance(checks, dict) or any(checks.get(name) is not True for name in REQUIRED_CHECKS):
        raise ValueError("Human review must explicitly pass every required quality check.")
    return {
        "review_status": "accepted",
        "reviewed_by": reviewer.strip(),
        "reviewed_at": reviewed_at,
        "report_sha256": report_hash,
        "corpus_sha256": current_hashes,
        "training_authorized": False,
    }
