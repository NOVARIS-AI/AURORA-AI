"""AAIA-first data intelligence preparation for multimodal learning candidates.

Audits curated staged files, computes hashes, detects exact duplicates, and creates
a human-review pack for AAIA. It never approves data, assigns final splits, executes
content, or starts training.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.modalities import ModalityManifestError, validate_modality_record


class DataIntelligenceError(ValueError):
    """Raised when a curated data batch cannot be safely prepared."""


def _safe_file(root: Path, artifact_ref: str, max_bytes: int) -> Path:
    if not isinstance(artifact_ref, str) or not artifact_ref.strip():
        raise DataIntelligenceError("artifact_ref must be a non-empty relative path.")
    relative = Path(artifact_ref)
    if relative.is_absolute() or any(part in {"..", ""} for part in relative.parts):
        raise DataIntelligenceError("artifact_ref must remain inside the staging root.")
    resolved_root = root.resolve(strict=True)
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise DataIntelligenceError("Symlinked artifacts are not accepted.")
    try:
        resolved = (root / relative).resolve(strict=True)
    except OSError as exc:
        raise DataIntelligenceError(f"Cannot resolve artifact: {exc}") from exc
    if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
        raise DataIntelligenceError("Artifact must be a regular file inside staging_root.")
    size = resolved.stat().st_size
    if size <= 0:
        raise DataIntelligenceError("Empty artifacts are not accepted.")
    if size > max_bytes:
        raise DataIntelligenceError(f"Artifact exceeds configured limit ({max_bytes} bytes).")
    return resolved


def prepare_data_intelligence_batch(
    manifest_path: str | Path,
    *,
    staging_root: str | Path,
    review_pack_path: str | Path,
    report_path: str | Path,
    max_artifact_bytes: int = 50 * 1024 * 1024,
) -> dict[str, Any]:
    """Audit staged records and write AAIA candidate templates for human review."""
    if max_artifact_bytes <= 0:
        raise DataIntelligenceError("max_artifact_bytes must be positive.")
    try:
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataIntelligenceError(f"Cannot read curated manifest: {exc}") from exc
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        raise DataIntelligenceError("Manifest must contain a non-empty records list.")
    root = Path(staging_root)
    if not root.is_dir():
        raise DataIntelligenceError("staging_root must be an existing directory.")

    seen_ids: set[str] = set()
    digest_to_sample: dict[str, str] = {}
    source_groups: dict[str, list[str]] = defaultdict(list)
    candidates: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            results.append({"index": index, "status": "blocked", "errors": ["Record must be an object."]})
            continue
        sample_id = record.get("sample_id")
        try:
            errors = validate_modality_record(record)
        except ModalityManifestError as exc:
            results.append({"index": index, "sample_id": sample_id, "status": "blocked_invalid_metadata", "errors": [str(exc)]})
            continue
        if isinstance(sample_id, str):
            if sample_id in seen_ids:
                errors.append("sample_id is duplicated in this manifest.")
            seen_ids.add(sample_id)
        if errors:
            results.append({"index": index, "sample_id": sample_id, "status": "blocked_invalid_metadata", "errors": errors})
            continue
        try:
            artifact = _safe_file(root, record["artifact_ref"], max_artifact_bytes)
            raw = artifact.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != record["content_sha256"]:
                raise DataIntelligenceError("Manifest SHA-256 does not match staged file bytes.")
            if digest in digest_to_sample:
                results.append({
                    "index": index, "sample_id": sample_id, "status": "duplicate_exact_bytes",
                    "duplicate_of_sample_id": digest_to_sample[digest], "content_sha256": digest,
                })
                continue
            digest_to_sample[digest] = sample_id
            source_groups[record["source_id"]].append(sample_id)
            candidate_id = f"data-{sample_id}"
            candidates.append({
                "candidate_id": candidate_id,
                "kind": "traditional_training_data",
                "evidence": {
                    "source_and_version": "PENDING_HUMAN_REVIEW: record exact source and version",
                    "content_sha256": digest,
                    "provenance": "PENDING_HUMAN_REVIEW: document origin and acquisition method",
                    "permission_basis": "PENDING_HUMAN_REVIEW: cite licence, ownership, or explicit permission",
                    "privacy_review": "pending",
                    "safety_review": "pending",
                    "quality_review": "pending",
                    "human_review": "pending",
                    "evaluation_plan": "PENDING_HUMAN_REVIEW: define independent held-out evaluation",
                },
                "sample": {
                    "sample_id": sample_id, "source_id": record["source_id"],
                    "modality": record["modality"], "media_type": record["media_type"],
                    "artifact_ref": record["artifact_ref"], "metadata": record["metadata"],
                    "source_context": record.get("source_context", {}),
                },
            })
            results.append({
                "index": index, "sample_id": sample_id, "status": "verified_pending_aaia_review",
                "content_sha256": digest, "candidate_id": candidate_id,
                "modality": record["modality"], "source_id": record["source_id"],
                "byte_count": len(raw),
            })
        except (OSError, DataIntelligenceError, ModalityManifestError) as exc:
            results.append({"index": index, "sample_id": sample_id, "status": "blocked", "errors": [str(exc)]})

    review_pack = {
        "schema_version": 1, "pipeline": "AURORA_AAIA_CANDIDATE_REVIEW_PACK_V1",
        "created_at": datetime.now(timezone.utc).isoformat(), "candidates": candidates,
        "instructions": [
            "Replace every PENDING_HUMAN_REVIEW field with specific evidence.",
            "Set privacy_review, safety_review, and quality_review to passed only after review.",
            "Set human_review to approved only after an authorised human reviews the exact content.",
            "Do not claim a licence or permission that has not been checked.",
            "Run the universal AAIA gate only after completing the evidence.",
        ],
        "approval_status": "not_approved", "training_eligible": False,
        "training_started": False, "weights_changed": False,
    }
    report = {
        "schema_version": 1, "pipeline": "AURORA_DATA_INTELLIGENCE_PREPARATION_V1",
        "created_at": datetime.now(timezone.utc).isoformat(), "input_record_count": len(records),
        "verified_unique_count": len(candidates),
        "duplicate_count": sum(item.get("status") == "duplicate_exact_bytes" for item in results),
        "blocked_count": sum(item.get("status") in {"blocked", "blocked_invalid_metadata"} for item in results),
        "source_group_count": len(source_groups),
        "source_groups": {key: sorted(value) for key, value in sorted(source_groups.items())},
        "modality_counts": {
            modality: sum(item.get("modality") == modality for item in results)
            for modality in sorted({item.get("modality") for item in results if item.get("modality")})
        },
        "results": results, "review_pack_path": str(review_pack_path),
        "review_pack_candidate_count": len(candidates), "approval_status": "not_approved",
        "training_eligible": False, "training_started": False, "weights_changed": False,
        "limitations": [
            "Metadata and byte integrity do not establish truth, licence rights, consent, or data quality.",
            "No semantic deduplication, fact verification, media decoding, or automatic modality classification is performed.",
            "Source groups are reported for later split isolation; this engine does not assign train/validation/test splits.",
        ],
    }
    review_path, report_file = Path(review_pack_path), Path(report_path)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(json.dumps(review_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
