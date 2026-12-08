"""Auditable S1 source, corpus, tokenizer and mixture readiness report."""
from __future__ import annotations
import json
import re
import hashlib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any
from aurora.s1_registry import validate_s1_registry
from aurora.tokenizer import ByteTokenizer

_RECORD_FIELDS = {"id", "lane", "modality", "text", "media_paths", "metadata"}
_SHA40 = re.compile(r"^[0-9a-f]{40}$")
_SHA64 = re.compile(r"^[0-9a-f]{64}$")

class S1ReadinessError(ValueError):
    """Raised when S1 audit inputs are malformed or unsafe."""

def _read_json(path: str | Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise S1ReadinessError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise S1ReadinessError(f"{label} must be a JSON object.")
    return value

def _safe_shard(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise S1ReadinessError("Every staged lane shard_path must be a non-empty relative path.")
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise S1ReadinessError(f"Shard path escapes the corpus root: {relative}")
    path = (root / Path(*rel.parts)).resolve()
    if root.resolve() not in path.parents:
        raise S1ReadinessError(f"Shard path escapes the corpus root: {relative}")
    return path

def _audit_review_ledger(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {"present": False, "status": "missing", "catalogue_entries": 0,
                "staged_sources": 0, "pending_entries": 0, "eligible_entries": 0,
                "reviewed_entries": 0}
    ledger = _read_json(path, "source review ledger")
    if ledger.get("schema_version") != 2 or ledger.get("training_authorized") is not False:
        raise S1ReadinessError("Unsupported or training-authorizing source review ledger.")
    catalogue, staged = ledger.get("catalogue_sources", []), ledger.get("sources", [])
    if not isinstance(catalogue, list) or not isinstance(staged, list):
        raise S1ReadinessError("Source review ledger sources must be arrays.")
    pending = eligible = reviewed = 0
    for item in catalogue + staged:
        if not isinstance(item, dict):
            raise S1ReadinessError("Every source review entry must be an object.")
        if item.get("review_status", "pending") == "pending":
            pending += 1
        else:
            reviewed += 1
        eligible += int(item.get("training_eligible") is True)
    return {"present": True, "status": ledger.get("status", "unknown"),
            "catalogue_entries": len(catalogue), "staged_sources": len(staged),
            "pending_entries": pending, "eligible_entries": eligible,
            "reviewed_entries": reviewed, "training_authorized": False}

def audit_s1_readiness(registry_path: str | Path,
                       staged_manifest_path: str | Path | None = None,
                       staged_root: str | Path | None = None,
                       review_ledger_path: str | Path | None = None) -> dict[str, Any]:
    """Audit source provenance, staged payloads, byte-tokenizer integrity and observed coverage."""
    registry = _read_json(registry_path, "S1 registry")
    registry_report = validate_s1_registry(registry)
    review_report = _audit_review_ledger(review_ledger_path)
    lane_counts, lane_bytes, source_counts, modality_counts = Counter(), Counter(), Counter(), Counter()
    issues: list[dict[str, str]] = []
    sample_ids: set[str] = set()
    text_bytes = byte_tokens = unpinned_records = empty_text_records = 0
    round_trip_failures = 0
    media_reference_count = 0
    media_reference_bytes = 0
    tokenizer = ByteTokenizer()
    staged_info: dict[str, Any] = {"present": False, "lane_count": 0, "sample_count": 0}
    if staged_manifest_path is not None:
        manifest_path = Path(staged_manifest_path)
        root = Path(staged_root) if staged_root is not None else manifest_path.parent
        manifest = _read_json(manifest_path, "staged corpus manifest")
        if manifest.get("schema_version") != 1:
            raise S1ReadinessError("Unsupported staged corpus manifest schema.")
        lanes = manifest.get("lanes")
        if not isinstance(lanes, list):
            raise S1ReadinessError("Staged corpus lanes must be an array.")
        staged_info.update({"present": True, "lane_count": len(lanes)})
        for lane_entry in lanes:
            if not isinstance(lane_entry, dict):
                raise S1ReadinessError("Every staged lane must be an object.")
            shard_value = lane_entry.get("shard_path")
            if not shard_value:
                continue
            shard = _safe_shard(root, shard_value)
            if not shard.is_file():
                raise S1ReadinessError(f"Declared shard does not exist: {shard_value}")
            with shard.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise S1ReadinessError(f"Invalid JSONL in {shard_value}:{line_number}") from exc
                    if not isinstance(row, dict) or set(row) != _RECORD_FIELDS:
                        raise S1ReadinessError(f"Invalid six-field record in {shard_value}:{line_number}")
                    sample_id = row.get("id")
                    if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in sample_ids:
                        raise S1ReadinessError(f"Missing or duplicate sample ID in {shard_value}:{line_number}")
                    sample_ids.add(sample_id)
                    lane, modality, metadata, sample_text = row.get("lane"), row.get("modality"), row.get("metadata"), row.get("text")
                    if not isinstance(lane, str) or lane != lane_entry.get("lane"):
                        raise S1ReadinessError(f"Lane mismatch in {shard_value}:{line_number}")
                    if not isinstance(modality, str) or not isinstance(metadata, dict):
                        raise S1ReadinessError(f"Invalid modality or metadata in {shard_value}:{line_number}")
                    if not isinstance(row.get("media_paths"), list) or not isinstance(sample_text, str):
                        raise S1ReadinessError(f"Invalid media_paths or text in {shard_value}:{line_number}")
                    for media_item in row["media_paths"]:
                        if not isinstance(media_item, dict):
                            issues.append({"code": "invalid_media_reference_record", "sample_id": sample_id})
                            continue
                        if media_item.get("reference_root") != "s1_corpus":
                            continue
                        media_reference_count += 1
                        reference = media_item.get("reference")
                        rel = PurePosixPath(reference) if isinstance(reference, str) else PurePosixPath("/")
                        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                            issues.append({"code": "unsafe_media_reference", "sample_id": sample_id})
                            continue
                        media_file = (root / Path(*rel.parts)).resolve()
                        if root.resolve() not in media_file.parents or not media_file.is_file():
                            issues.append({"code": "missing_media_payload", "sample_id": sample_id})
                            continue
                        expected_hash = media_item.get("sha256")
                        actual_hash = hashlib.sha256(media_file.read_bytes()).hexdigest()
                        if not isinstance(expected_hash, str) or actual_hash != expected_hash:
                            issues.append({"code": "media_payload_hash_mismatch", "sample_id": sample_id})
                            continue
                        media_reference_bytes += media_file.stat().st_size
                    if not sample_text.strip():
                        empty_text_records += 1
                    raw = sample_text.encode("utf-8")
                    ids = tokenizer.encode(sample_text)
                    round_trip_failures += int(tokenizer.decode(ids) != sample_text)
                    text_bytes += len(raw)
                    byte_tokens += len(ids)
                    lane_counts[lane] += 1
                    lane_bytes[lane] += len(raw)
                    modality_counts[modality] += 1
                    source_counts[str(metadata.get("source_repo") or metadata.get("source_id") or "unknown")] += 1
                    revision = metadata.get("source_revision")
                    if not isinstance(revision, str) or not (_SHA40.fullmatch(revision) or _SHA64.fullmatch(revision)):
                        unpinned_records += 1
                        issues.append({"code": "source_revision_not_immutable", "sample_id": sample_id})
                    if metadata.get("training_status") not in ("not_approved", "pending"):
                        issues.append({"code": "unexpected_training_status", "sample_id": sample_id})
        staged_info.update({"sample_count": len(sample_ids),
            "lane_sample_counts": dict(sorted(lane_counts.items())),
            "lane_text_bytes": dict(sorted(lane_bytes.items())),
            "modality_record_counts": dict(sorted(modality_counts.items())),
            "source_record_counts": dict(sorted(source_counts.items())),
            "materialized_media_reference_count": media_reference_count,
            "verified_media_payload_bytes": media_reference_bytes})
    if round_trip_failures:
        issues.append({"code": "byte_tokenizer_round_trip_failure", "count": str(round_trip_failures)})
    if empty_text_records:
        issues.append({"code": "empty_text_records", "count": str(empty_text_records)})
    blockers = []
    if registry_report["master_directory_candidate_count"] + registry_report["previous_user_source_count"]:
        blockers.append("catalogue_sources_not_fully_reviewed")
    if not review_report["present"]:
        blockers.append("source_review_ledger_missing")
    if review_report["pending_entries"]:
        blockers.append("source_reviews_pending")
    if not staged_info["present"] or not sample_ids:
        blockers.append("staged_text_corpus_missing")
    if unpinned_records:
        blockers.append("source_revisions_not_immutable")
    if round_trip_failures:
        blockers.append("tokenizer_round_trip_failed")
    if empty_text_records:
        blockers.append("empty_text_records_present")
    if issues:
        blockers.append("staged_corpus_integrity_issues")
    blockers.append("exact_sample_training_rights_receipts_not_verified_by_this_audit")
    return {
        "schema_version": 1, "report_type": "aurora_s1_readiness_audit",
        "status": "blocked" if blockers else "candidate_ready_for_human_signoff",
        "registry": registry_report, "source_review": review_report,
        "staged_corpus": staged_info,
        "tokenizer": {"name": "byte-v1", "vocab_size": tokenizer.vocab_size,
            "utf8_bytes": text_bytes, "token_count": byte_tokens,
            "bytes_per_token": text_bytes / byte_tokens if byte_tokens else None,
            "round_trip_failures": round_trip_failures,
            "round_trip_exact": round_trip_failures == 0, "migration_authorized": False},
        "data_mixture": {"status": "observed_coverage_only_no_sampling_weights_applied",
            "lane_token_counts": dict(sorted(lane_bytes.items())),
            "lane_token_share": ({k: v / byte_tokens for k, v in sorted(lane_bytes.items())} if byte_tokens else {}),
            "sampling_weights_configured": False,
            "note": "Observed staged text-byte counts only; not approved or intended training proportions."},
        "issues": issues, "blockers": sorted(set(blockers)),
        "training_authorized": False, "training_started": False, "weights_changed": False,
        "note": "A structural audit cannot establish rights, privacy, quality or training permission. Exact-sample rights receipts and authorised human review remain mandatory."
    }
