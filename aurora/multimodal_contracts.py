"""Open-world typed contracts and integrity checks for multimodal training manifests.

This module validates metadata and payload integrity only. It does not decode media,
verify semantic alignment, authenticate licence issuers, or grant legal permission.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_SPLITS = {"train", "validation", "test"}
_RIGHTS_ALLOWED = {"cleared_for_specific_use"}
_PRIVACY_ALLOWED = {"public_non_personal", "consented"}
_SAFETY_ALLOWED = {"approved"}
_TRAINING_ALLOWED = {"approved"}


class MultimodalManifestError(ValueError):
    """Raised when a multimodal manifest is malformed or unsafe to train from."""


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MultimodalManifestError(f"{field} must be a non-empty string.")
    return value.strip()


def _safe_payload_path(value: Any) -> PurePosixPath:
    raw = _require_string(value, "payload_path")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise MultimodalManifestError(f"Unsafe relative payload_path: {raw}")
    if "\\" in raw:
        raise MultimodalManifestError("payload_path must use POSIX separators.")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _optional_nonnegative_number(value: Any, field: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MultimodalManifestError(f"{field} must be a finite non-negative number.")
    if not math.isfinite(float(value)) or value < 0:
        raise MultimodalManifestError(f"{field} must be a finite non-negative number.")


def validate_multimodal_manifest(
    manifest_path: str | Path,
    payload_root: str | Path,
    *,
    verify_payloads: bool = True,
) -> dict[str, Any]:
    """Validate a training-ready manifest and optionally hash every referenced payload.

    Modality identifiers are intentionally open-world: unknown but well-formed
    modality IDs are accepted. Training approval is explicit and per segment.
    """
    manifest_file = Path(manifest_path)
    root = Path(payload_root).resolve()
    try:
        document = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MultimodalManifestError(f"Cannot read multimodal manifest: {exc}") from exc

    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
        raise MultimodalManifestError(f"Manifest schema_version must be {SCHEMA_VERSION}.")
    if document.get("manifest_type") != "aurora_multimodal_training":
        raise MultimodalManifestError("manifest_type must be aurora_multimodal_training.")
    rows = document.get("samples")
    if not isinstance(rows, list) or not rows:
        raise MultimodalManifestError("samples must be a non-empty list.")

    seen_ids: set[str] = set()
    source_splits: dict[str, str] = {}
    seen_payloads: set[tuple[str, str]] = set()
    modality_counts: dict[str, int] = {}
    split_counts = {split: 0 for split in sorted(_SPLITS)}
    verified_bytes = 0
    segment_count = 0

    for row_index, row in enumerate(rows):
        prefix = f"samples[{row_index}]"
        if not isinstance(row, dict):
            raise MultimodalManifestError(f"{prefix} must be an object.")
        sample_id = _require_string(row.get("sample_id"), f"{prefix}.sample_id")
        if sample_id in seen_ids:
            raise MultimodalManifestError(f"Duplicate sample_id: {sample_id}")
        seen_ids.add(sample_id)

        split = row.get("split")
        if split not in _SPLITS:
            raise MultimodalManifestError(f"{prefix}.split must be one of {sorted(_SPLITS)}.")
        split_counts[split] += 1
        source_id = _require_string(row.get("source_id"), f"{prefix}.source_id")
        previous_split = source_splits.setdefault(source_id, split)
        if previous_split != split:
            raise MultimodalManifestError(
                f"Source {source_id} appears in multiple splits; source isolation is required."
            )
        segments = row.get("segments")
        if not isinstance(segments, list) or not segments:
            raise MultimodalManifestError(f"{prefix}.segments must be a non-empty list.")

        for segment_index, segment in enumerate(segments):
            sp = f"{prefix}.segments[{segment_index}]"
            if not isinstance(segment, dict):
                raise MultimodalManifestError(f"{sp} must be an object.")
            modality = _require_string(segment.get("modality"), f"{sp}.modality")
            if not _IDENTIFIER.fullmatch(modality):
                raise MultimodalManifestError(f"{sp}.modality is not a valid extensible identifier.")
            _require_string(segment.get("media_type"), f"{sp}.media_type")
            _require_string(segment.get("encoding"), f"{sp}.encoding")
            payload_rel = _safe_payload_path(segment.get("payload_path"))
            expected_hash = segment.get("sha256")
            if not isinstance(expected_hash, str) or not _SHA256.fullmatch(expected_hash):
                raise MultimodalManifestError(f"{sp}.sha256 must be a lowercase SHA-256 digest.")
            expected_bytes = segment.get("byte_length")
            if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
                raise MultimodalManifestError(f"{sp}.byte_length must be a non-negative integer.")

            for key in ("timestamp_seconds", "duration_seconds", "sample_rate_hz"):
                _optional_nonnegative_number(segment.get(key), f"{sp}.{key}")
            for key in ("units", "coordinate_frame", "schema_ref", "alignment_group"):
                if segment.get(key) is not None:
                    _require_string(segment[key], f"{sp}.{key}")
            confidence = segment.get("alignment_confidence")
            if confidence is not None and (
                isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence)) or not 0 <= confidence <= 1
            ):
                raise MultimodalManifestError(f"{sp}.alignment_confidence must be between 0 and 1.")
            if segment.get("alignment_confidence") is not None and not segment.get("alignment_group"):
                raise MultimodalManifestError(f"{sp}.alignment_confidence requires alignment_group.")

            governance = segment.get("governance")
            if not isinstance(governance, dict):
                raise MultimodalManifestError(f"{sp}.governance must be an object.")
            for key, allowed in (
                ("rights", _RIGHTS_ALLOWED), ("privacy", _PRIVACY_ALLOWED),
                ("safety", _SAFETY_ALLOWED), ("training_eligibility", _TRAINING_ALLOWED),
            ):
                if governance.get(key) not in allowed:
                    raise MultimodalManifestError(
                        f"{sp}.governance.{key} is not approved for training."
                    )
            receipt_id = governance.get("permission_receipt_id")
            if not isinstance(receipt_id, str) or not receipt_id.strip():
                raise MultimodalManifestError(f"{sp}.governance.permission_receipt_id is required.")

            resolved = (root / Path(*payload_rel.parts)).resolve()
            if root not in resolved.parents:
                raise MultimodalManifestError(f"{sp}.payload_path escapes payload_root.")
            if verify_payloads:
                if not resolved.is_file():
                    raise MultimodalManifestError(f"Missing payload for {sample_id}: {payload_rel}")
                actual_size = resolved.stat().st_size
                if actual_size != expected_bytes:
                    raise MultimodalManifestError(f"Payload byte_length mismatch for {sample_id}.")
                if _sha256(resolved) != expected_hash:
                    raise MultimodalManifestError(f"Payload SHA-256 mismatch for {sample_id}.")
                verified_bytes += actual_size
            payload_key = (str(payload_rel), expected_hash)
            if payload_key in seen_payloads:
                raise MultimodalManifestError(f"Duplicate payload reference: {payload_rel}")
            seen_payloads.add(payload_key)
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
            segment_count += 1

    return {
        "status": "validated_metadata_and_payload_integrity" if verify_payloads else "validated_metadata_only",
        "sample_count": len(rows),
        "segment_count": segment_count,
        "modality_counts": dict(sorted(modality_counts.items())),
        "split_counts": split_counts,
        "verified_payload_bytes": verified_bytes if verify_payloads else None,
        "semantic_alignment_verified": False,
        "rights_legally_certified": False,
    }
