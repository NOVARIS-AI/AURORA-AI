"""Explicit human-review attestations for registered dataset sources.

An approval record is an operator's documented review decision, not a legal
certification. The ledger is append-only and scoped to foundation pretraining.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.dataset_registry import list_registered_datasets


class DatasetReviewError(ValueError):
    """Raised when a dataset review cannot be recorded or used safely."""


def _read_reviews(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetReviewError(f"Invalid review ledger JSON on line {line_no}.") from exc
        if not isinstance(row, dict) or not isinstance(row.get("dataset_sha256"), str):
            raise DatasetReviewError(f"Invalid review ledger record on line {line_no}.")
        rows.append(row)
    return rows


def record_dataset_review(
    registry_path: str | Path,
    review_ledger_path: str | Path,
    *,
    dataset_sha256: str,
    reviewer: str,
    review_basis: str,
    decision: str,
    scope: str = "foundation_pretraining",
) -> dict[str, Any]:
    """Append a source-hash-bound review decision after human review."""
    if scope != "foundation_pretraining":
        raise DatasetReviewError("Only foundation_pretraining review scope is supported.")
    if decision not in {"approved", "rejected"}:
        raise DatasetReviewError("Decision must be 'approved' or 'rejected'.")
    if not reviewer.strip() or not review_basis.strip():
        raise DatasetReviewError("Reviewer and review basis must be documented.")
    records = list_registered_datasets(registry_path)
    source = next((r for r in records if r.get("sha256") == dataset_sha256), None)
    if source is None:
        raise DatasetReviewError("Dataset SHA-256 is not present in the registry.")
    ledger = Path(review_ledger_path)
    existing = _read_reviews(ledger)
    row = {
        "schema_version": 1,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha256,
        "dataset_name": source.get("dataset_name"),
        "scope": scope,
        "decision": decision,
        "reviewer": reviewer.strip(),
        "review_basis": review_basis.strip(),
        "attestation": (
            "Human review was recorded by the named reviewer. This is an operator "
            "attestation, not legal advice or independent proof of rights."
        ),
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\\n")
    return row


def latest_dataset_reviews(review_ledger_path: str | Path) -> dict[str, dict[str, Any]]:
    """Return the latest review decision for each source hash and scope."""
    latest: dict[str, dict[str, Any]] = {}
    for row in _read_reviews(Path(review_ledger_path)):
        if row.get("scope") == "foundation_pretraining":
            latest[row["dataset_sha256"]] = row
    return latest
