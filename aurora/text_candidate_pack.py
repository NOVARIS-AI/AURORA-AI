"""Assemble source-attributed text candidates without approving training.

Only actual text payloads from explicit source adapters are considered. Metadata-only
records are excluded. Every staged item remains rights/privacy pending, has no split,
and cannot be consumed by the trainer until a separate reviewed manifest and exact
rights receipts are created.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

MAX_CANDIDATE_BYTES = 1_000_000
MIN_CANDIDATE_BYTES = 200
PRIVACY_PATTERNS = {
    "email_like_data": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    "phone_like_data": re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)"),
    "patient_identifier_language": re.compile(r"(?i)\b(?:patient name|medical record number|hospital number|date of birth)\b"),
    "case_report_personal_detail": re.compile(r"(?i)\b(?:case report|case presentation)\b.{0,180}\b(?:aged?\s+\d{1,3}|\d{1,3}[- ]year[- ]old)\b"),
    "github_access_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "aws_access_key_id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "openai_style_api_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "bearer_credential": re.compile(r"(?i)\bauthorization\s*:\s*bearer\s+[A-Za-z0-9._~+/-]{20,}"),
    "private_key_header": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def _jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield {"__candidate_pack_error__": f"malformed_jsonl_line:{line_no}"}
                continue
            if not isinstance(row, dict):
                yield {"__candidate_pack_error__": f"non_object_jsonl_row:{line_no}"}
                continue
            yield row


def _text_and_metadata(row: dict[str, Any], input_path: Path) -> tuple[str | None, dict[str, Any], str]:
    source_id = row.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("missing_source_id")
    if row.get("metadata_only") is True or row.get("full_text_fetched") is False and not any(
        isinstance(row.get(key), str) and row.get(key).strip()
        for key in ("content", "definition_text")
    ):
        return None, {}, "metadata_only"

    text = row.get("content")
    if not isinstance(text, str) or not text.strip():
        text = row.get("definition_text")
    if not isinstance(text, str) or not text.strip():
        relative = row.get("relative_path")
        if isinstance(relative, str) and relative.strip():
            path = (input_path.parent / relative).resolve()
            if input_path.parent.resolve() not in path.parents or not path.is_file():
                raise ValueError("text_path_missing_or_escaping_source_directory")
            text = path.read_text(encoding="utf-8")
    if not isinstance(text, str) or not text.strip():
        return None, {}, "no_text_payload"

    metadata = {
        "source_id": source_id,
        "source": row.get("source") or row.get("provider"),
        "title": row.get("title"),
        "source_url": row.get("article_url") or row.get("source_url") or row.get("landing_url") or row.get("entity_url"),
        "revision_id": row.get("revision_id"),
        "revision_timestamp": row.get("revision_timestamp"),
        "license": row.get("license") or row.get("source_license") or row.get("content_license"),
        "license_url": row.get("license_url"),
        "attribution": row.get("attribution"),
        "doi": row.get("doi"),
        "pmcid": row.get("pmcid"),
        "entity_id": row.get("entity_id"),
        "statement_count": row.get("statement_count"),
        "reference_urls": row.get("reference_urls"),
        "evidence_status": row.get("evidence_status"),
        "knowledge_status": row.get("knowledge_status"),
        "retrieved_at": row.get("retrieved_at"),
        "upstream_content_sha256": row.get("content_sha256"),
        "upstream_rights_status": row.get("rights_status") or row.get("training_status"),
        "upstream_privacy_status": row.get("privacy_status"),
        "possible_personal_data": row.get("possible_personal_data") is True,
    }
    return text, metadata, "text_payload"


def build_text_candidate_pack(input_paths: list[str | Path], output_dir: str | Path) -> dict[str, Any]:
    if not input_paths:
        raise ValueError("At least one explicit JSONL text source is required")
    output = Path(output_dir).resolve()
    text_dir = output / "candidates"
    metadata_dir = output / "provenance"
    text_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    staged: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    seen_sources: set[str] = set()
    seen_hashes: dict[str, str] = {}
    duplicate_provenance: list[dict[str, Any]] = []
    input_summaries: list[dict[str, Any]] = []
    intake_ledger: list[dict[str, Any]] = []

    for raw_input in input_paths:
        source_file = Path(raw_input).resolve()
        if not source_file.is_file():
            input_summaries.append({"path": str(source_file), "status": "missing"})
            skipped["missing_input_file"] = skipped.get("missing_input_file", 0) + 1
            continue
        count = 0
        for row in _jsonl(source_file):
            count += 1
            if "__candidate_pack_error__" in row:
                reason = str(row["__candidate_pack_error__"])
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            try:
                text, provenance, kind = _text_and_metadata(row, source_file)
                if kind != "text_payload":
                    skipped[kind] = skipped.get(kind, 0) + 1
                    intake_ledger.append({"source_file": source_file.name, "source_id": row.get("source_id"), "intake_status": "retained_reference_only", "learning_label": "insufficient_text_for_assessment", "reason": kind, "training_eligible": False})
                    continue
                raw = text.encode("utf-8")
                if len(raw) < MIN_CANDIDATE_BYTES or len(raw) > MAX_CANDIDATE_BYTES:
                    reason = "text_too_short" if len(raw) < MIN_CANDIDATE_BYTES else "text_over_size_cap"
                    skipped[reason] = skipped.get(reason, 0) + 1
                    intake_ledger.append({"source_file": source_file.name, "source_id": provenance["source_id"], "content_sha256": hashlib.sha256(raw).hexdigest(), "byte_count": len(raw), "intake_status": "retained_for_later_assessment", "learning_label": "low_signal_or_size_review", "reason": reason, "training_eligible": False})
                    continue
                source_id = provenance["source_id"]
                digest = hashlib.sha256(raw).hexdigest()
                expected = provenance.get("upstream_content_sha256")
                if isinstance(expected, str) and expected and expected != digest:
                    quarantined.append({"source_id": source_id, "reason": "upstream_content_hash_mismatch", "learning_label": "integrity_conflict", "content_sha256": digest, "training_eligible": False})
                    intake_ledger.append({"source_file": source_file.name, "source_id": source_id, "content_sha256": digest, "intake_status": "retained_quarantine_reference", "learning_label": "integrity_conflict", "training_eligible": False})
                    continue
                flags = [name for name, pattern in PRIVACY_PATTERNS.items() if pattern.search(text)]
                upstream_privacy_pending = (
                    provenance.get("possible_personal_data") is True
                    or provenance.get("upstream_privacy_status") in {
                        "needs_content_screening", "privacy_review_required",
                        "possible_personal_data", "unassessed",
                        "automated_pattern_screen_pending",
                        "automated_pattern_screen_pending_candidate_pack",
                        "privacy_screen_pending",
                    }
                )
                if flags or upstream_privacy_pending:
                    reason = "privacy_pattern_quarantine" if flags else "upstream_privacy_review_required"
                    quarantine_flags = flags or ["upstream_privacy_screening_required"]
                    quarantined.append({
                        "source_id": source_id,
                        "source_url": provenance.get("source_url"),
                        "license": provenance.get("license"),
                        "license_url": provenance.get("license_url"),
                        "upstream_privacy_status": provenance.get("upstream_privacy_status"),
                        "content_sha256": digest,
                        "reason": reason,
                        "learning_label": "sensitive_private_do_not_train",
                        "flags": quarantine_flags,
                        "training_eligible": False,
                    })
                    intake_ledger.append({"source_file": source_file.name, "source_id": source_id, "content_sha256": digest, "intake_status": "retained_restricted_quarantine_reference", "learning_label": "sensitive_private_do_not_train", "reason": reason, "training_eligible": False})
                    continue
                if source_id in seen_sources:
                    skipped["duplicate_source_id"] = skipped.get("duplicate_source_id", 0) + 1
                    intake_ledger.append({"source_file": source_file.name, "source_id": source_id, "content_sha256": digest, "intake_status": "retained_duplicate_reference", "learning_label": "duplicate_provenance", "training_eligible": False})
                    continue
                if digest in seen_hashes:
                    skipped["duplicate_content"] = skipped.get("duplicate_content", 0) + 1
                    intake_ledger.append({"source_file": source_file.name, "source_id": source_id, "content_sha256": digest, "intake_status": "retained_duplicate_reference", "learning_label": "duplicate_provenance", "duplicate_of_sample_id": seen_hashes[digest], "training_eligible": False})
                    duplicate_provenance.append({
                        "duplicate_of_sample_id": seen_hashes[digest],
                        "duplicate_source_id": source_id,
                        "source_url": provenance.get("source_url"),
                        "license": provenance.get("license"),
                        "content_sha256": digest,
                    })
                    continue

                sample_id = "candidate-" + hashlib.sha256((source_id + ":" + digest).encode()).hexdigest()[:24]
                relative_text = f"candidates/{sample_id}.txt"
                relative_meta = f"provenance/{sample_id}.json"
                (output / relative_text).write_bytes(raw)
                sidecar = {
                    "schema_version": 1,
                    **provenance,
                    "candidate_sample_id": sample_id,
                    "content_sha256": digest,
                    "byte_count": len(raw),
                    "source_record_file": source_file.name,
                    "rights_status": "pending_external_review",
                    "privacy_status": "automated_pattern_screen_pass_requires_external_review",
                    "safety_status": "not_assessed",
                    "training_approved": False,
                    "training_status": "not_assessed_not_approved",
                    "learning_label": "unassessed", "truth_status": "unverified",
                    "stance_label": "not_assessed", "good_bad_ugly": "unclassified",
                }
                sidecar_bytes = (json.dumps(sidecar, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
                (output / relative_meta).write_bytes(sidecar_bytes)
                staged.append({
                    "sample_id": sample_id,
                    "source_id": source_id,
                    "source": provenance.get("source"),
                    "path": relative_text,
                    "content_sha256": digest,
                    "byte_count": len(raw),
                    "provenance_path": relative_meta,
                    "provenance_sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
                    "source_url": provenance.get("source_url"),
                    "license": provenance.get("license"),
                    "split": None,
                    "rights_status": "pending_external_review",
                    "privacy_status": "automated_pattern_screen_pass_requires_external_review",
                    "safety_status": "not_assessed",
                    "training_approved": False,
                    "training_use": "not_approved",
                    "learning_label": "unassessed", "truth_status": "unverified",
                    "stance_label": "not_assessed", "good_bad_ugly": "unclassified",
                })
                intake_ledger.append({"source_file": source_file.name, "source_id": source_id, "sample_id": sample_id, "content_sha256": digest, "intake_status": "preserved_candidate", "learning_label": "unassessed", "truth_status": "unverified", "training_eligible": False})
                seen_sources.add(source_id)
                seen_hashes[digest] = sample_id
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                quarantined.append({"source_file": source_file.name, "source_id": row.get("source_id"), "reason": str(exc)[:240], "learning_label": "needs_repair_or_investigation", "training_eligible": False})
                intake_ledger.append({"source_file": source_file.name, "source_id": row.get("source_id"), "intake_status": "retained_quarantine_reference", "learning_label": "needs_repair_or_investigation", "reason": str(exc)[:240], "training_eligible": False})
        input_summaries.append({"path": source_file.name, "status": "read", "records_seen": count})

    manifest = {
        "schema_version": 1,
        "pipeline": "AURORA_TEXT_CANDIDATE_PACK_V1",
        "purpose": "review_and_rights_assessment_only",
        "candidate_count": len(staged),
        "samples": staged,
        "training_approved": False,
        "training_manifest_created": False,
        "training_splits_assigned": False,
        "training_started": False,
        "weights_changed": False,
        "note": "Preserve-first intake retains candidate records, duplicates, low-signal items and restricted quarantine references with labels. Sensitive raw text is not copied into the general candidate area. Truth/quality labels remain separate from rights, privacy and safety gates.",
    }
    source_counts: dict[str, int] = {}
    for item in staged:
        source_name = str(item.get("source") or "unknown")
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
    report = {
        "schema_version": 1,
        "status": "candidate_pack_built",
        "input_files": input_summaries,
        "candidate_count": len(staged),
        "total_candidate_bytes": sum(item["byte_count"] for item in staged),
        "source_counts": dict(sorted(source_counts.items())),
        "quarantined_count": len(quarantined),
        "preserved_intake_ledger_count": len(intake_ledger),
        "good_bad_ugly_classification": "labels_pending_assessment_not_truth_verdicts",
        "skipped_counts": skipped,
        "training_approved": False,
        "training_manifest_created": False,
        "training_splits_assigned": False,
        "training_started": False,
        "weights_changed": False,
    }
    (output / "intake-ledger.json").write_text(json.dumps(intake_ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "duplicate-provenance.json").write_text(json.dumps(duplicate_provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "candidate-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "candidate-quarantine.json").write_text(json.dumps(quarantined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "candidate-pack-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
