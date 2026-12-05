"""AURORA's modality catalogue and AAIA-gated multimodal manifest validation.

This module validates metadata and exact-byte approval receipts. It does not decode
media, train encoders, or claim that a modality is model-supported yet.
"""
from __future__ import annotations

import re
from typing import Any

from aurora.learning_gate import LearningGateError, verify_learning_gate_approval


# Status describes the repository implementation, not the ambition or roadmap.
MODALITIES: dict[str, dict[str, Any]] = {
    "text": {"family": "language", "status": "baseline", "media_types": ["text/plain", "text/markdown"], "required_metadata": ["encoding"]},
    "documents": {"family": "language", "status": "research_scaffold", "media_types": ["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"], "required_metadata": ["document_format"]},
    "code": {"family": "structured_symbols", "status": "research_scaffold", "media_types": ["text/x-source-code", "application/json"], "required_metadata": ["language_or_schema"]},
    "mathematics": {"family": "structured_symbols", "status": "research_scaffold", "media_types": ["text/plain", "application/x-latex", "application/json"], "required_metadata": ["representation"]},
    "tables": {"family": "structured_data", "status": "research_scaffold", "media_types": ["text/csv", "application/json"], "required_metadata": ["row_count", "columns"]},
    "images": {"family": "vision", "status": "research_scaffold", "media_types": ["image/jpeg", "image/png", "image/webp"], "required_metadata": ["width", "height"]},
    "audio": {"family": "audio", "status": "research_scaffold", "media_types": ["audio/wav", "audio/flac", "audio/mpeg", "audio/ogg"], "required_metadata": ["sample_rate_hz", "channels", "duration_seconds"]},
    "speech": {"family": "audio_language", "status": "research_scaffold", "media_types": ["audio/wav", "audio/flac", "audio/mpeg", "audio/ogg"], "required_metadata": ["sample_rate_hz", "language", "transcript_status"]},
    "music": {"family": "audio", "status": "research_scaffold", "media_types": ["audio/wav", "audio/flac", "audio/mpeg", "audio/ogg", "application/x-midi"], "required_metadata": ["duration_seconds", "representation"]},
    "video": {"family": "vision_audio", "status": "research_scaffold", "media_types": ["video/mp4", "video/webm", "video/quicktime"], "required_metadata": ["width", "height", "frame_rate", "frame_count"]},
    "3d_geometry": {"family": "spatial", "status": "research_scaffold", "media_types": ["model/gltf+json", "model/obj", "application/octet-stream"], "required_metadata": ["coordinate_frame", "units"]},
    "spatial_motion": {"family": "spatial_action", "status": "research_scaffold", "media_types": ["application/json", "application/octet-stream"], "required_metadata": ["coordinate_frame", "units", "action_schema"]},
    "robotics_actions": {"family": "embodied_action", "status": "research_scaffold", "media_types": ["application/json", "application/octet-stream"], "required_metadata": ["environment_id", "action_schema", "safety_review_id"]},
    "sensor_timeseries": {"family": "time_series", "status": "research_scaffold", "media_types": ["text/csv", "application/json", "application/octet-stream"], "required_metadata": ["sensor_type", "units", "timestamp_basis"]},
    "geospatial": {"family": "spatial_data", "status": "research_scaffold", "media_types": ["application/geo+json", "application/json"], "required_metadata": ["coordinate_reference_system"]},
    "scientific_data": {"family": "scientific", "status": "research_scaffold", "media_types": ["text/csv", "application/json", "application/octet-stream"], "required_metadata": ["domain", "units_or_schema"]},
    "biological_sequences": {"family": "scientific_sequence", "status": "research_scaffold", "media_types": ["text/plain", "application/json"], "required_metadata": ["sequence_type", "reference_or_provenance"]},
    "graphs_knowledge": {"family": "relational", "status": "research_scaffold", "media_types": ["application/json", "text/turtle"], "required_metadata": ["node_schema", "edge_schema"]},
    "tool_traces": {"family": "interaction", "status": "research_scaffold", "media_types": ["application/json", "application/x-ndjson"], "required_metadata": ["tool_schema_version", "outcome_label"]},
}

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class ModalityManifestError(ValueError):
    """Raised when a multimodal sample lacks required structure or provenance."""


def modality_catalog() -> dict[str, dict[str, Any]]:
    """Return a copy-safe, JSON-friendly catalogue for planning and reports."""
    return {
        name: {
            "family": spec["family"],
            "status": spec["status"],
            "media_types": list(spec["media_types"]),
            "required_metadata": list(spec["required_metadata"]),
        }
        for name, spec in MODALITIES.items()
    }


def validate_modality_record(record: dict[str, Any]) -> list[str]:
    """Return deterministic validation errors for one staged sample."""
    if not isinstance(record, dict):
        raise ModalityManifestError("Each modality record must be an object.")
    errors: list[str] = []
    modality = record.get("modality")
    if modality not in MODALITIES:
        raise ModalityManifestError(
            f"Unknown modality {modality!r}; choose a registered modality."
        )
    spec = MODALITIES[modality]
    for field in ("sample_id", "source_id", "artifact_ref"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            errors.append(f"{field} must be a non-empty string.")
    digest = record.get("content_sha256")
    if not isinstance(digest, str) or not _HASH_RE.fullmatch(digest):
        errors.append("content_sha256 must be a 64-character lowercase SHA-256 hex digest.")
    media_type = record.get("media_type")
    if media_type not in spec["media_types"]:
        errors.append(f"media_type must be one of: {', '.join(spec['media_types'])}.")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("metadata must be an object.")
        metadata = {}
    for field in spec["required_metadata"]:
        if field not in metadata or metadata[field] in (None, "", [], {}):
            errors.append(f"metadata.{field} is required for modality {modality}.")
    if modality in {"images", "video"}:
        for field in ("width", "height"):
            value = metadata.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                errors.append(f"metadata.{field} must be a positive integer.")
    if modality in {"audio", "speech"}:
        rate = metadata.get("sample_rate_hz")
        if not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0:
            errors.append("metadata.sample_rate_hz must be a positive integer.")
    if modality in {"audio", "music"}:
        duration = metadata.get("duration_seconds")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration <= 0:
            errors.append("metadata.duration_seconds must be positive.")
    if modality == "video":
        fps = metadata.get("frame_rate")
        frames = metadata.get("frame_count")
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0:
            errors.append("metadata.frame_rate must be positive.")
        if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
            errors.append("metadata.frame_count must be a positive integer.")
    if modality == "tables":
        rows = metadata.get("row_count")
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
            errors.append("metadata.row_count must be a non-negative integer.")
        if not isinstance(metadata.get("columns"), list) or not metadata["columns"]:
            errors.append("metadata.columns must be a non-empty list.")
    return errors


def validate_multimodal_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a manifest without reading media or approving any sample for learning."""
    if not isinstance(records, list):
        raise ModalityManifestError("Manifest must be a list of sample records.")
    seen: set[str] = set()
    results = []
    for index, record in enumerate(records):
        errors = validate_modality_record(record)
        sample_id = record.get("sample_id") if isinstance(record, dict) else None
        if isinstance(sample_id, str) and sample_id in seen:
            errors.append("sample_id is duplicated in this manifest.")
        elif isinstance(sample_id, str):
            seen.add(sample_id)
        results.append({"index": index, "sample_id": sample_id, "valid": not errors, "errors": errors})
    valid_count = sum(item["valid"] for item in results)
    return {
        "schema_version": 1,
        "validator": "AURORA_MULTIMODAL_MANIFEST_V1",
        "sample_count": len(results),
        "valid_count": valid_count,
        "invalid_count": len(results) - valid_count,
        "all_samples_valid": valid_count == len(results),
        "learning_approved": False,
        "training_started": False,
        "results": results,
        "note": "Structural validity is not rights approval, factual verification, AAIA approval, modality support in the model, or training eligibility.",
    }


def require_aaia_approval(record: dict[str, Any], report_path: str) -> dict[str, Any]:
    """Require the universal AAIA receipt for the exact bytes of a staged sample."""
    errors = validate_modality_record(record)
    if errors:
        raise ModalityManifestError("Invalid modality record: " + "; ".join(errors))
    try:
        return verify_learning_gate_approval(
            report_path,
            kind="traditional_training_data",
            content_sha256=record["content_sha256"],
        )
    except LearningGateError as exc:
        raise ModalityManifestError(str(exc)) from exc
