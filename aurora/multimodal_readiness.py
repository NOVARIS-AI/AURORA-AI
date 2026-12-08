"""Audit real staged modality payloads against AURORA's decoder and training contracts."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

LANE_TO_MODALITY = {
    "text_language": "text", "code_software": "code", "mathematics": "mathematics",
    "images_diagrams": "images", "structured_data": "tables", "audio_speech": "audio",
    "music": "music", "video_motion": "video", "science_physics": "scientific_data",
    "biology_microscopy": "biological_sequences", "chemistry_molecules": "scientific_data",
    "geospatial": "geospatial", "sensors_timeseries": "sensor_timeseries",
    "robotics_actions": "robotics_actions", "three_d_spatial": "3d_geometry",
    "graphs_networks": "graphs_knowledge", "documents": "documents",
    "haptics": "spatial_motion", "real_time_streams": "video",
    "long_context_memory": "documents",
}

_SYMBOLIC_MEDIA = {
    "text/plain", "text/markdown", "text/x-source-code", "application/x-latex",
    "text/turtle", "application/x-ndjson", "application/json",
}
_SUPPORTED_DECODERS = (
    {(name, media) for name in ("text", "code", "mathematics", "biological_sequences", "tool_traces", "documents") for media in _SYMBOLIC_MEDIA}
    | {("images", media) for media in ("image/jpeg", "image/png", "image/webp")}
    | {("documents", media) for media in ("application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
    | {("video", media) for media in ("video/mp4", "video/webm", "video/quicktime")}
    | {(name, media) for name in ("tables", "scientific_data", "sensor_timeseries", "geospatial") for media in ("text/csv", "application/json")}
    | {("geospatial", "application/geo+json")}
    | {(name, "application/json") for name in ("spatial_motion", "robotics_actions", "3d_geometry", "graphs_knowledge")}
    | {("3d_geometry", media) for media in ("model/obj", "model/gltf+json")}
    | {("music", "application/x-midi")}
    | {(name, media) for name in ("audio", "speech", "music") for media in ("audio/wav", "audio/flac", "audio/mpeg", "audio/ogg")}
)

def _native_media_signature_matches(media_type: str, raw: bytes) -> bool:
    """Independently check container signatures before counting native media."""
    if media_type == "audio/wav":
        return len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"WAVE"
    if media_type == "audio/flac":
        return raw.startswith(b"fLaC")
    if media_type == "audio/ogg":
        return raw.startswith(b"OggS")
    if media_type == "audio/mpeg":
        return raw.startswith(b"ID3") or (
            len(raw) > 1 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0
        )
    if media_type == "video/mp4":
        return len(raw) >= 12 and raw[4:8] == b"ftyp"
    if media_type == "video/webm":
        return raw.startswith(b"\x1aE\xdf\xa3")
    if media_type == "video/quicktime":
        return len(raw) >= 12 and raw[4:8] == b"ftyp"
    if media_type == "application/pdf":
        return raw.startswith(b"%PDF-")
    if media_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        if not raw.startswith(b"PK"):
            return False
        try:
            import io, zipfile
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = set(archive.namelist())
            return "[Content_Types].xml" in names and "word/document.xml" in names
        except (OSError, ValueError, zipfile.BadZipFile):
            return False
    if media_type == "image/png":
        return raw.startswith(b"\x89PNG\r\n\x1a\n")
    if media_type == "image/jpeg":
        return raw.startswith(b"\xff\xd8\xff")
    if media_type == "image/webp":
        return len(raw) >= 12 and raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
    return True


class MultimodalReadinessError(ValueError):
    """Invalid candidate corpus or discovery report."""

def audit_multimodal_readiness(
    manifest_path: str | Path,
    staging_root: str | Path,
    discovery_report_path: str | Path,
) -> dict[str, Any]:
    """Verify staged bytes, decoder availability, lane coverage and remaining gates."""
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        discovery = json.loads(Path(discovery_report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MultimodalReadinessError(f"Cannot read candidate manifest/discovery report: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("purpose") != "aurora_multimodal_candidate_staging":
        raise MultimodalReadinessError("Manifest purpose must be aurora_multimodal_candidate_staging.")
    records = manifest.get("records")
    lanes = discovery.get("lanes") if isinstance(discovery, dict) else None
    if not isinstance(records, list) or not isinstance(lanes, list):
        raise MultimodalReadinessError("Manifest records and discovery lanes must be lists.")
    root = Path(staging_root).resolve()
    if not root.is_dir():
        raise MultimodalReadinessError("staging_root must be an existing directory.")
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    decoder_ready: Counter[str] = Counter()
    native_media_counts: Counter[str] = Counter()
    native_lane_media_counts: Counter[str] = Counter()
    unsupported: list[dict[str, str]] = []
    invalid: list[dict[str, str]] = []
    for row in records:
        if not isinstance(row, dict):
            invalid.append({"sample_id": "<unknown>", "reason": "record_not_object"})
            continue
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            invalid.append({"sample_id": str(sample_id), "reason": "missing_or_duplicate_sample_id"})
            continue
        seen.add(sample_id)
        modality, media_type = row.get("modality"), row.get("media_type")
        relative, digest = row.get("artifact_ref"), row.get("content_sha256")
        if not all(isinstance(value, str) and value for value in (modality, media_type, relative, digest)):
            invalid.append({"sample_id": sample_id, "reason": "missing_modality_media_type_path_or_hash"})
            continue
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            invalid.append({"sample_id": sample_id, "reason": "unsafe_artifact_path"})
            continue
        cursor = root
        has_symlink = False
        for part in rel.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                has_symlink = True
                break
        path = cursor.resolve()
        if has_symlink or root not in path.parents or not path.is_file():
            invalid.append({"sample_id": sample_id, "reason": "artifact_missing_or_outside_staging_root"})
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            invalid.append({"sample_id": sample_id, "reason": "sha256_mismatch"})
            continue
        if (media_type.startswith(("audio/", "video/", "image/")) or media_type in ("application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")) and not _native_media_signature_matches(media_type, raw):
            invalid.append({"sample_id": sample_id, "reason": "native_media_signature_mismatch"})
            continue
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        source_lane = str(metadata.get("source_lane", "unclassified"))
        counts[source_lane] += 1
        modality_counts[modality] += 1
        if media_type.startswith("audio/"):
            native_media_counts["audio"] += 1
            native_lane_media_counts[source_lane] += 1
        elif media_type.startswith("video/"):
            native_media_counts["video"] += 1
            native_lane_media_counts[source_lane] += 1
        elif media_type.startswith("image/"):
            native_media_counts["images"] += 1
            native_lane_media_counts[source_lane] += 1
        elif media_type in ("application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"):
            native_media_counts["documents"] += 1
            native_lane_media_counts[source_lane] += 1
        if (modality, media_type) in _SUPPORTED_DECODERS:
            decoder_ready[modality] += 1
        else:
            unsupported.append({"sample_id": sample_id, "modality": modality, "media_type": media_type})
    lane_discovery: dict[str, dict[str, Any]] = {}
    for item in lanes:
        if isinstance(item, dict) and isinstance(item.get("lane"), str):
            lane_discovery[item["lane"]] = item
    lane_report = []
    for lane, modality in LANE_TO_MODALITY.items():
        found = lane_discovery.get(lane, {})
        lane_report.append({
            "lane": lane, "model_modality": modality,
            "hub_candidates": int(found.get("candidate_count", 0) or 0),
            "metadata_allowlisted_candidates": int(found.get("training_candidate_count", 0) or 0),
            "payload_samples_staged": int(counts.get(lane, 0)),
            "native_media_payloads_staged": int(native_lane_media_counts.get(lane, 0)),
            "payload_decoder_supported": int(decoder_ready.get(modality, 0)),
        })
    total = len(records)
    return {
        "schema_version": 1, "algorithm": "AURORA_MULTIMODAL_READINESS_AUDIT_V1",
        "candidate_samples": total, "verified_payload_samples": total - len(invalid),
        "modality_counts": dict(sorted(modality_counts.items())),
        "decoder_supported_counts": dict(sorted(decoder_ready.items())),
        "native_media_counts": dict(sorted(native_media_counts.items())),
        "invalid_samples": invalid, "unsupported_decoder_samples": unsupported,
        "lane_coverage": lane_report,
        "gates": {
            "payload_integrity": "passed" if not invalid else "blocked",
            "decoder_coverage": "partial" if unsupported else "passed",
            "aaia_approval": "pending_not_created_by_ingest",
            "source_isolated_train_validation_test_splits": "pending",
            "exact_sample_training_rights": "pending",
            "quality_and_privacy_review": "pending",
        },
        "training_ready": False, "training_authorized": False,
        "training_started": False, "weights_changed": False,
        "note": "A verified payload and available decoder are not training approval. The separate AAIA, source-isolated split, privacy/quality and exact-sample rights gates remain mandatory.",
    }
