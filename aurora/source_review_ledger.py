"""Create a source-level review ledger from staged corpus metadata.

The ledger is an administrative checklist only. It never changes per-sample
approvals or produces a training rights receipt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def create_source_review_ledger(manifest_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported staged corpus manifest.")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Manifest records must be a list.")

    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        context = record.get("source_context")
        if not isinstance(context, dict):
            context = {}
        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            continue
        item = grouped.setdefault(source_id, {
            "source_id": source_id,
            "dataset_id": context.get("dataset_id"),
            "dataset_url": context.get("dataset_url"),
            "revision": context.get("revision"),
            "split": context.get("split"),
            "declared_license_claim": context.get("license_claim"),
            "sample_count": 0,
            "sample_ids": [],
            "review_status": "pending",
            "review_fields": {
                "exact_release_or_revision": None,
                "license_or_permission_evidence_url": None,
                "license_scope_and_restrictions": None,
                "data_subject_privacy_review": None,
                "quality_and_duplicate_review": None,
                "benchmark_contamination_review": None,
                "reviewer": None,
                "reviewed_at": None,
                "decision_rationale": None,
            },
            "warning": "Do not mark approved based only on public availability or this generated ledger.",
        })
        item["sample_count"] += 1
        sample_id = record.get("sample_id")
        if isinstance(sample_id, str):
            item["sample_ids"].append(sample_id)

    sources = sorted(grouped.values(), key=lambda x: x["source_id"])
    ledger = {
        "schema_version": 1,
        "purpose": "aurora_source_rights_privacy_quality_review",
        "status": "review_pending",
        "training_authorized": False,
        "source_count": len(sources),
        "sample_count": sum(x["sample_count"] for x in sources),
        "sources": sources,
        "note": "Source-level review does not replace exact-sample rights receipts or per-sample approvals.",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ledger
