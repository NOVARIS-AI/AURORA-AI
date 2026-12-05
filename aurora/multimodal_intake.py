"""Safe staging and AAIA-gated intake for multimodal training samples.

This stage verifies bytes and lightweight container structure. It never executes code,
decodes untrusted media, grants learning eligibility without AAIA, or starts training.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from aurora.modalities import (
    ModalityManifestError,
    require_aaia_approval,
    validate_modality_record,
)


class MultimodalIntakeError(ValueError):
    """Raised when a staged sample cannot safely enter the intake pipeline."""


def _safe_artifact(root: Path, artifact_ref: str, max_bytes: int) -> Path:
    if not isinstance(artifact_ref, str) or not artifact_ref.strip():
        raise MultimodalIntakeError("artifact_ref must be a non-empty relative path.")
    relative = Path(artifact_ref)
    if relative.is_absolute() or any(part in {"..", ""} for part in relative.parts):
        raise MultimodalIntakeError("artifact_ref must be a safe relative path inside the staging root.")
    root_resolved = root.resolve(strict=True)
    candidate = root / relative
    # Reject symlinks in every path component, including a symlinked final file.
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise MultimodalIntakeError("Symlinks are not allowed in staged artifact paths.")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise MultimodalIntakeError(f"Cannot resolve staged artifact: {exc}") from exc
    if not resolved.is_relative_to(root_resolved):
        raise MultimodalIntakeError("artifact_ref resolves outside the staging root.")
    if not resolved.is_file():
        raise MultimodalIntakeError("Staged artifact must be a regular file.")
    size = resolved.stat().st_size
    if size <= 0:
        raise MultimodalIntakeError("Empty staged artifacts are not accepted.")
    if size > max_bytes:
        raise MultimodalIntakeError(
            f"Artifact is {size} bytes; configured limit is {max_bytes} bytes."
        )
    return resolved


def _check_lightweight_structure(record: dict[str, Any], raw: bytes) -> dict[str, Any]:
    modality = record["modality"]
    media_type = record["media_type"]
    checks: dict[str, Any] = {"container_checked": False, "parsed_records": None}
    if media_type not in {"application/json", "application/geo+json", "model/gltf+json", "text/csv"} and modality in {"text", "code", "mathematics", "biological_sequences"}:
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise MultimodalIntakeError(f"{modality} sample is not valid UTF-8: {exc}") from exc
        if not text.strip():
            raise MultimodalIntakeError(f"{modality} sample contains no non-whitespace content.")
        checks.update({"container_checked": True, "character_count": len(text)})
    elif media_type in {"application/json", "application/geo+json", "model/gltf+json"}:
        try:
            parsed = json.loads(raw.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MultimodalIntakeError(f"Invalid JSON container: {exc}") from exc
        if not isinstance(parsed, (dict, list)):
            raise MultimodalIntakeError("JSON samples must contain an object or array.")
        checks.update({"container_checked": True, "json_top_level": "object" if isinstance(parsed, dict) else "array"})
    elif media_type == "text/csv":
        try:
            text = raw.decode("utf-8-sig", errors="strict")
            rows = list(csv.reader(io.StringIO(text)))
        except (UnicodeDecodeError, csv.Error) as exc:
            raise MultimodalIntakeError(f"Invalid CSV container: {exc}") from exc
        if not rows or not rows[0] or not any(cell.strip() for cell in rows[0]):
            raise MultimodalIntakeError("CSV must contain a non-empty header row.")
        width = len(rows[0])
        inconsistent = [index + 1 for index, row in enumerate(rows[1:], 2) if len(row) != width]
        if inconsistent:
            raise MultimodalIntakeError(
                "CSV rows have inconsistent column counts at row(s): "
                + ", ".join(map(str, inconsistent[:10]))
            )
        checks.update({"container_checked": True, "row_count": max(0, len(rows) - 1), "column_count": width})
    else:
        # Binary media is deliberately not decoded in this dependency-light stage.
        checks["container_checked"] = False
        checks["note"] = "Binary media bytes and metadata only; dedicated decoder validation is still required."
    return checks


def prepare_multimodal_batch(
    manifest_path: str | Path,
    *,
    staging_root: str | Path,
    aaia_report_path: str | Path,
    max_artifact_bytes: int = 50 * 1024 * 1024,
) -> dict[str, Any]:
    """Verify sample bytes, structure and exact-hash AAIA receipts for a batch."""
    if max_artifact_bytes <= 0:
        raise MultimodalIntakeError("max_artifact_bytes must be positive.")
    manifest_file = Path(manifest_path)
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MultimodalIntakeError(f"Cannot read multimodal manifest: {exc}") from exc
    if isinstance(payload, dict):
        records = payload.get("records")
    else:
        records = payload
    if not isinstance(records, list):
        raise MultimodalIntakeError("Manifest must be a list or an object containing a records list.")

    root = Path(staging_root)
    if not root.exists() or not root.is_dir():
        raise MultimodalIntakeError("staging_root must be an existing directory.")
    seen: set[str] = set()
    results = []
    for index, record in enumerate(records):
        errors = validate_modality_record(record)
        sample_id = record.get("sample_id") if isinstance(record, dict) else None
        if isinstance(sample_id, str):
            if sample_id in seen:
                errors.append("sample_id is duplicated in this manifest.")
            seen.add(sample_id)
        if errors:
            results.append({"index": index, "sample_id": sample_id, "status": "blocked_invalid_manifest", "errors": errors})
            continue
        try:
            artifact = _safe_artifact(root, record["artifact_ref"], max_artifact_bytes)
            raw = artifact.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != record["content_sha256"]:
                raise MultimodalIntakeError("Staged artifact SHA-256 does not match the manifest.")
            structure = _check_lightweight_structure(record, raw)
            receipt = require_aaia_approval(record, str(aaia_report_path))
            results.append({
                "index": index,
                "sample_id": sample_id,
                "status": "aaia_approved_staged_for_modality_adapter",
                "artifact_ref": record["artifact_ref"],
                "content_sha256": digest,
                "modality": record["modality"],
                "structure": structure,
                "aaia_candidate_id": receipt["candidate_id"],
                "training_started": False,
                "weights_changed": False,
            })
        except (OSError, MultimodalIntakeError, ModalityManifestError) as exc:
            results.append({
                "index": index,
                "sample_id": sample_id,
                "status": "blocked",
                "errors": [str(exc)],
            })

    approved = sum(item["status"] == "aaia_approved_staged_for_modality_adapter" for item in results)
    return {
        "schema_version": 1,
        "pipeline": "AURORA_MULTIMODAL_STAGING_INTAKE_V1",
        "sample_count": len(results),
        "approved_staged_count": approved,
        "blocked_count": len(results) - approved,
        "results": results,
        "training_started": False,
        "weights_changed": False,
        "note": "AAIA approval and structural checks stage samples only. Modality-specific decoding, adapter validation, dataset split controls, and a separate approved training run are still required.",
    }
