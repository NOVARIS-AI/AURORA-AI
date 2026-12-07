"""Non-mutating audit of staged frontier records for text-training preparation.

This audit never upgrades approvals, creates a training manifest, or certifies
rights. It reports which independently supplied gates and text artifacts are
still missing, without printing source text.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from aurora.frontier_training_data import _extract_text


_REQUIRED_GATES = {
    "rights": ("rights_status", "cleared"),
    "privacy": ("privacy_status", "approved"),
    "quality": ("quality_status", "approved"),
    "training": ("training_status", "approved"),
}


def audit_frontier_training_readiness(
    manifest_path: str | Path, staged_root: str | Path, *,
    context_bytes: int = 4096,
) -> dict[str, Any]:
    if context_bytes < 1:
        raise ValueError("context_bytes must be positive.")
    manifest_file = Path(manifest_path)
    root = Path(staged_root).resolve()
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported staged frontier manifest schema.")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Staged frontier manifest must contain records.")

    gate_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    revision_counts: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()
    eligible_text_bytes = 0
    eligible_long_docs = 0
    eligible_sources: set[str] = set()
    staged_text_bytes = 0
    staged_long_docs = 0
    staged_text_sources: set[str] = set()
    text_available = 0
    integrity_valid = 0
    approved_rows = 0

    for record in records:
        if not isinstance(record, dict):
            rejection_counts["invalid_record"] += 1
            continue
        source_id = record.get("source_id")
        if isinstance(source_id, str) and source_id:
            source_counts[source_id] += 1
        family = record.get("family")
        if isinstance(family, str) and family:
            family_counts[family] += 1
        modalities = record.get("modalities") or ([record.get("modality")] if record.get("modality") else [])
        if isinstance(modalities, list):
            for modality in set(x for x in modalities if isinstance(x, str) and x):
                modality_counts[modality] += 1

        context = record.get("source_context")
        if not isinstance(context, dict):
            context = {}
        revision = context.get("revision")
        if isinstance(revision, str) and revision:
            revision_counts[revision] += 1
        else:
            revision_counts["missing"] += 1
        gates_ok = True
        for gate, (field, expected) in _REQUIRED_GATES.items():
            passed = context.get(field) == expected
            if passed:
                gate_counts[gate + "_approved"] += 1
            else:
                gate_counts[gate + "_missing_or_unapproved"] += 1
                rejection_counts[gate + "_not_approved"] += 1
                gates_ok = False

        artifact_ref = record.get("artifact_ref")
        if not isinstance(artifact_ref, str) or Path(artifact_ref).name != artifact_ref:
            rejection_counts["invalid_artifact_reference"] += 1
            continue
        artifact = (root / artifact_ref).resolve()
        if root not in artifact.parents or not artifact.is_file():
            rejection_counts["missing_artifact"] += 1
            continue
        try:
            raw = artifact.read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            rejection_counts["invalid_artifact"] += 1
            continue
        if not isinstance(data, dict):
            rejection_counts["non_object_artifact"] += 1
            continue
        artifact_digest = record.get("artifact_sha256")
        if artifact_digest is not None and hashlib.sha256(raw).hexdigest() != artifact_digest:
            rejection_counts["artifact_hash_mismatch"] += 1
            continue
        content_digest = record.get("content_sha256")
        if content_digest is not None:
            canonical = json.dumps(data, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8")
            if hashlib.sha256(canonical).hexdigest() != content_digest:
                rejection_counts["content_hash_mismatch"] += 1
                continue
        integrity_valid += 1
        text = _extract_text(data)
        if text:
            text_available += 1
            staged_bytes = len(text.encode("utf-8"))
            staged_text_bytes += staged_bytes
            staged_long_docs += staged_bytes > context_bytes
            if isinstance(source_id, str) and source_id:
                staged_text_sources.add(source_id)
        else:
            rejection_counts["no_text_view"] += 1
            continue
        if gates_ok:
            approved_rows += 1
            nbytes = len(text.encode("utf-8"))
            eligible_text_bytes += nbytes
            eligible_long_docs += nbytes > context_bytes
            if isinstance(source_id, str) and source_id:
                eligible_sources.add(source_id)

    blockers = []
    if approved_rows == 0:
        blockers.append("No staged records have all four independent source_context approvals.")
    if eligible_text_bytes < 10_000_000:
        blockers.append("Approved text is below the 10 MB engineering threshold.")
    if eligible_long_docs < 100:
        blockers.append("Fewer than 100 approved text documents exceed the configured context.")
    unpinned_rows = sum(count for revision, count in revision_counts.items()
                        if not (len(revision) == 40 and all(ch in "0123456789abcdefABCDEF" for ch in revision)))
    if unpinned_rows:
        blockers.append(f"{unpinned_rows} staged records do not have immutable 40-character source revisions.")

    return {
        "schema_version": 1,
        "experiment": "AURORA_FRONTIER_TEXT_TRAINING_READINESS_AUDIT",
        "status": "blocked" if blockers else "candidate_for_exact_manifest_and_rights_review",
        "training_started": False,
        "weights_updated": False,
        "training_authorized": False,
        "rows_declared": len(records),
        "rows_with_valid_artifacts": integrity_valid,
        "rows_with_text_view": text_available,
        "rows_passing_four_source_context_gates": approved_rows,
        "staged_text_bytes_not_approval": staged_text_bytes,
        "staged_documents_longer_than_context_not_approval": staged_long_docs,
        "staged_text_unique_sources_not_approval": len(staged_text_sources),
        "approved_text_bytes": eligible_text_bytes,
        "approved_documents_longer_than_context": eligible_long_docs,
        "approved_unique_sources": len(eligible_sources),
        "context_bytes": context_bytes,
        "gate_counts": dict(gate_counts),
        "rejection_counts": dict(rejection_counts),
        "source_coverage": dict(source_counts),
        "source_revision_coverage": dict(revision_counts),
        "capability_family_coverage": dict(family_counts),
        "modality_coverage": dict(modality_counts),
        "blockers": blockers,
        "note": "This is a staged-data readiness audit only. It does not authenticate approvals, issue exact-sample rights receipts, or create a training manifest.",
    }
