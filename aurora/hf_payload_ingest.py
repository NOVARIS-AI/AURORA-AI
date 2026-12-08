"""Bounded, license-screened Hugging Face payload staging for AURORA.

Only exact permissive metadata claims are considered for staging. Every dataset
is rechecked and pinned before streaming. Staged samples remain pending: this
module never creates AAIA decisions, rights receipts, training approval, or
training jobs. Remote dataset code is not enabled.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import signal
import struct
import wave
from pathlib import Path
from typing import Any

from aurora.source_policy import classify_source_metadata


class HFPayloadIngestError(ValueError):
    """Invalid bounded Hub payload-ingest request."""


_LANE_MODALITY = {
    "text_language": "text",
    "code_software": "code",
    "mathematics": "mathematics",
    "images_diagrams": "images",
    "structured_data": "tables",
    "audio_speech": "audio",
    "music": "music",
    "video_motion": "video",
    "science_physics": "scientific_data",
    "biology_microscopy": "biological_sequences",
    "chemistry_molecules": "scientific_data",
    "geospatial": "geospatial",
    "sensors_timeseries": "sensor_timeseries",
    "robotics_actions": "robotics_actions",
    "three_d_spatial": "3d_geometry",
    "graphs_networks": "graphs_knowledge",
    "documents": "documents",
    "haptics": "spatial_motion",
    "real_time_streams": "video",
    "long_context_memory": "documents",
}
_TEXT_KEYS = (
    "text", "content", "document", "body", "question", "answer",
    "caption", "transcript", "description", "prompt", "problem", "sequence", "smiles", "formula", "molecular_formula",
    "solution", "code", "completion",
)


def _safe_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in _TEXT_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(f"{key}: {value.strip()}")
    return "\n\n".join(parts)[:100_000]


def _image_bytes(value: Any) -> tuple[bytes, int, int] | None:
    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, (bytes, bytearray)):
            try:
                from PIL import Image
                with Image.open(io.BytesIO(raw)) as image:
                    width, height = image.size
                    out = io.BytesIO()
                    image.convert("RGB").save(out, format="PNG")
                    return out.getvalue(), width, height
            except Exception:
                return None
        value = value.get("path")
    try:
        from PIL import Image
        if hasattr(value, "save") and hasattr(value, "size"):
            image = value
            width, height = image.size
            out = io.BytesIO()
            image.convert("RGB").save(out, format="PNG")
            return out.getvalue(), width, height
        if isinstance(value, str) and Path(value).is_file():
            with Image.open(value) as image:
                width, height = image.size
                out = io.BytesIO()
                image.convert("RGB").save(out, format="PNG")
                return out.getvalue(), width, height
    except Exception:
        return None
    return None


def _audio_bytes(value: Any) -> tuple[bytes, int] | None:
    if not isinstance(value, dict):
        return None
    samples = value.get("array")
    rate = value.get("sampling_rate")
    if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
        return None
    if hasattr(samples, "tolist"):
        samples = samples.tolist()
    if not isinstance(samples, list) or not samples:
        return None
    if isinstance(samples[0], list):
        channels = len(samples[0])
        if channels not in (1, 2) or any(not isinstance(row, list) or len(row) != channels for row in samples):
            return None
        frames = samples
    else:
        channels = 1
        frames = [[sample] for sample in samples]
    pcm = bytearray()
    for frame in frames:
        for sample in frame:
            try:
                number = float(sample)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number):
                return None
            number = max(-1.0, min(1.0, number))
            pcm.extend(struct.pack("<h", round(number * 32767)))
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(pcm))
    return out.getvalue(), rate


def _audio_payload(value: Any, *, max_bytes: int = 32 * 1024 * 1024) -> tuple[bytes, str, dict[str, Any]] | None:
    """Preserve bounded encoded audio or encode decoded sample arrays as WAV."""
    if not isinstance(value, dict):
        return None
    raw = value.get("bytes")
    path_value = value.get("path")
    source_path = None
    if isinstance(raw, (bytes, bytearray)):
        payload = bytes(raw)
    elif isinstance(path_value, str):
        try:
            source_path = Path(path_value)
            if not source_path.is_file() or source_path.stat().st_size > max_bytes:
                return None
            payload = source_path.read_bytes()
        except OSError:
            return None
    else:
        converted = _audio_bytes(value)
        if converted is None:
            return None
        payload, rate = converted
        return payload, "audio/wav", {"sample_rate_hz": rate, "encoding": "pcm_s16le"}
    if not payload or len(payload) > max_bytes:
        return None
    suffix = source_path.suffix.lower() if source_path else ""
    if len(payload) >= 12 and payload.startswith(b"RIFF") and payload[8:12] == b"WAVE":
        media_type = "audio/wav"
    elif payload.startswith(b"fLaC"):
        media_type = "audio/flac"
    elif payload.startswith(b"OggS"):
        media_type = "audio/ogg"
    elif payload.startswith(b"ID3") or (len(payload) > 1 and payload[0] == 0xFF and payload[1] & 0xE0 == 0xE0):
        media_type = "audio/mpeg"
    else:
        return None
    return payload, media_type, {"encoded_bytes": len(payload), "encoding": media_type}



def _document_payload(value: Any, *, max_bytes: int = 48 * 1024 * 1024) -> tuple[bytes, str, dict[str, Any]] | None:
    """Read bounded PDF/DOCX bytes and identify the real document container."""
    if isinstance(value, dict):
        raw, path_value = value.get("bytes"), value.get("path")
    elif isinstance(value, (bytes, bytearray)):
        raw, path_value = value, None
    else:
        raw, path_value = None, value if isinstance(value, str) else None
    if isinstance(raw, (bytes, bytearray)):
        payload = bytes(raw)
    elif isinstance(path_value, str):
        try:
            path = Path(path_value)
            if not path.is_file() or path.stat().st_size > max_bytes:
                return None
            payload = path.read_bytes()
        except OSError:
            return None
    else:
        return None
    if not payload or len(payload) > max_bytes:
        return None
    if payload.startswith(b"%PDF-"):
        return payload, "application/pdf", {"encoded_bytes": len(payload), "encoding": "pdf"}
    if payload.startswith(b"PK"):
        try:
            import zipfile
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = set(archive.namelist())
                if "[Content_Types].xml" in names and "word/document.xml" in names:
                    return payload, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", {
                        "encoded_bytes": len(payload), "encoding": "docx"
                    }
        except (OSError, ValueError, zipfile.BadZipFile):
            return None
    return None


def _document_file_name(row: dict[str, Any], repo_id: str, revision: str) -> str | None:
    """Resolve a safe file path from a pinned dataset's document feature."""
    prefix = f"hf://datasets/{repo_id}@{revision}/"
    for key, item in row.items():
        if "document" not in str(key).lower() and "pdf" not in str(key).lower() and "file" not in str(key).lower():
            continue
        candidate = item.get("path") if isinstance(item, dict) else item
        if not isinstance(candidate, str) or not candidate.startswith(prefix):
            continue
        relative = candidate[len(prefix):]
        parts = relative.split("/")
        if not relative or any(part in ("", ".", "..") for part in parts) or "\\\\" in relative:
            return None
        return relative
    return None

def _video_payload(value: Any, *, max_bytes: int = 64 * 1024 * 1024) -> tuple[bytes, str] | None:
    """Read an already-encoded video payload without invoking remote or native decoders."""
    if isinstance(value, dict):
        raw = value.get("bytes")
        path_value = value.get("path")
    elif isinstance(value, (bytes, bytearray)):
        raw, path_value = value, None
    else:
        raw, path_value = None, value if isinstance(value, str) else None
    source_path = None
    if isinstance(raw, (bytes, bytearray)):
        payload = bytes(raw)
    elif isinstance(path_value, str):
        try:
            source_path = Path(path_value)
            if not source_path.is_file() or source_path.stat().st_size > max_bytes:
                return None
            payload = source_path.read_bytes()
        except OSError:
            return None
    else:
        return None
    if not payload or len(payload) > max_bytes:
        return None
    suffix = source_path.suffix.lower() if source_path else ""
    if payload.startswith(b"\x1aE\xdf\xa3"):
        return payload, "video/webm"
    if len(payload) >= 12 and payload[4:8] == b"ftyp":
        return payload, "video/mp4"
    return None


def _json_safe(value: Any, depth: int = 0) -> Any:
    if depth > 5:
        return "[MAX_DEPTH]"
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        result = {}
        for key, item in list(value.items())[:80]:
            name = str(key)[:100]
            if re.search(r"(password|secret|api.?key|access.?token)", name, re.I):
                result[name] = "[REDACTED]"
            elif isinstance(item, (bytes, bytearray)):
                result[name] = "[BINARY_PAYLOAD_OMITTED]"
            else:
                result[name] = _json_safe(item, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth + 1) for item in value[:80]]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist(), depth + 1)
    return str(value)[:500]


def _video_file_name(row: dict[str, Any], repo_id: str, revision: str) -> str | None:
    """Resolve a safe video path from common Hub row and encoded HF URI shapes."""
    value = row.get("file_name") or row.get("video_file_name")
    if not isinstance(value, str):
        for key, item in row.items():
            if "video" not in str(key).lower() and "clip" not in str(key).lower():
                continue
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                value = item["path"]
                break
    if not isinstance(value, str):
        return None
    # HF Video(decode=False) commonly returns an hf:// URI rather than a local path.
    prefix = f"hf://datasets/{repo_id}@{revision}/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    elif value.startswith("hf://"):
        return None
    relative = Path(value)
    if (
        relative.is_absolute()
        or "\\" in value
        or ".." in relative.parts
        or relative.suffix.lower() not in {".mp4", ".mov", ".m4v", ".webm"}
    ):
        return None
    return relative.as_posix()


def _disable_media_decoding(dataset: Any, datasets_module: Any) -> Any:
    """Keep HF Audio/Video columns encoded so staging avoids native decoders."""
    # Streaming IterableDataset exposes decode(False), disabling media
    # decoders even when feature constructors cannot be resolved for casting.
    decode = getattr(dataset, "decode", None)
    if callable(decode):
        try:
            decoded = decode(False)
            if decoded is not None:
                return decoded
        except (TypeError, ValueError, AttributeError):
            pass
    features = getattr(dataset, "features", None)
    cast_column = getattr(dataset, "cast_column", None)
    if not isinstance(features, dict) or not callable(cast_column):
        return dataset
    for column, feature in features.items():
        feature_name = type(feature).__name__.lower()
        if feature_name not in {"audio", "video"}:
            continue
        feature_class = getattr(datasets_module, type(feature).__name__, None)
        if feature_class is not None:
            dataset = dataset.cast_column(column, feature_class(decode=False))
    return dataset


def _materialize_row(row: dict[str, Any], lane: str) -> tuple[str, bytes, str, dict[str, Any]] | None:
    modality = _LANE_MODALITY.get(lane)
    if modality is None:
        return None
    if modality == "images":
        for key, value in row.items():
            if "image" not in str(key).lower():
                continue
            # Some multimodal datasets group several image feature values in
            # a list (for example, document pages). Stage the first valid page
            # as a native image rather than serializing its bytes as metadata.
            candidates = value if isinstance(value, list) else [value]
            for candidate in candidates:
                result = _image_bytes(candidate)
                if result:
                    raw, width, height = result
                    return modality, raw, "image/png", {"width": width, "height": height}
    if modality == "documents":
        for key, value in row.items():
            if any(term in str(key).lower() for term in ("document", "pdf", "file")):
                result = _document_payload(value)
                if result:
                    raw, media_type, metadata = result
                    return modality, raw, media_type, metadata
    if modality in {"audio", "music"}:
        for key, value in row.items():
            if any(term in str(key).lower() for term in ("audio", "sound", "music")):
                result = _audio_payload(value)
                if result:
                    raw, media_type, metadata = result
                    return modality, raw, media_type, metadata
    if modality == "video":
        for key, value in row.items():
            if "video" in str(key).lower() or "clip" in str(key).lower():
                result = _video_payload(value)
                if result:
                    raw, media_type = result
                    return modality, raw, media_type, {"encoded_bytes": len(raw)}
    # Preserve structured scientific records as typed JSON instead of flattening
    # them into prose. These payloads are still candidates, not model-ready tensors.
    if modality in {"tables", "scientific_data", "sensor_timeseries", "geospatial"}:
        values = row.get("values")
        if isinstance(values, list) and values and all(isinstance(item, list) for item in values):
            raw = (json.dumps({"values": _json_safe(values)}, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            return modality, raw, "application/json", {"feature_width": len(values[0]), "representation": "numeric_matrix"}
        if modality == "geospatial":
            geometry = row.get("geometry")
            if isinstance(geometry, dict):
                geojson = {"type": "Feature", "geometry": _json_safe(geometry), "properties": _json_safe(row.get("properties", {}))}
                raw = (json.dumps(geojson, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                return modality, raw, "application/geo+json", {"representation": "geojson_feature"}
            coordinate_keys = ("coordinates", "coordinate", "lat_lon", "location", "bbox", "bounds")
            structured = {key: row[key] for key in coordinate_keys if key in row and row[key] is not None}
            if structured:
                raw = (json.dumps(_json_safe(structured), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                return modality, raw, "application/json", {"representation": "geospatial_coordinates"}
        if modality == "scientific_data":
            molecule_keys = ("smiles", "canonical_smiles", "molecular_formula", "formula", "atom_features", "bond_features", "coordinates", "target", "property", "label")
            structured = {key: row[key] for key in molecule_keys if key in row and row[key] is not None}
            if structured:
                raw = (json.dumps(_json_safe(structured), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                return modality, raw, "application/json", {"representation": "scientific_record"}
        if modality == "sensor_timeseries":
            sensor_keys = ("timestamp", "timestamps", "time", "times", "signal", "series", "samples", "values", "acceleration", "gyroscope", "position", "orientation", "force")
            structured = {key: row[key] for key in sensor_keys if key in row and row[key] is not None}
            if structured:
                raw = (json.dumps(_json_safe(structured), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                return modality, raw, "application/json", {"representation": "sensor_timeseries_record"}
        if modality == "tables":
            structured = _json_safe(row)
            raw = (json.dumps(structured, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            return modality, raw, "application/json", {"representation": "table_record"}
    if modality in {"robotics_actions", "spatial_motion", "3d_geometry"}:
        coordinates = row.get("coordinates", row.get("positions"))
        if isinstance(coordinates, list) and coordinates:
            payload = {"coordinates": coordinates, "kind_ids": row.get("kind_ids", [0] * len(coordinates))}
            raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            return modality, raw, "application/json", {"coordinate_steps": len(coordinates)}
    if modality == "graphs_knowledge" and isinstance(row.get("nodes"), list) and isinstance(row.get("edges"), list):
        raw = (json.dumps({"node_features": row["nodes"], "edges": row["edges"]}, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        return modality, raw, "application/json", {"node_count": len(row["nodes"]), "edge_count": len(row["edges"])}
    if modality == "geospatial" and isinstance(row.get("geometry"), dict):
        geojson = {"type": "Feature", "geometry": row["geometry"], "properties": _json_safe(row.get("properties", {}))}
        raw = (json.dumps(geojson, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        return modality, raw, "application/geo+json", {}
    text = _safe_text(row)
    if not text:
        # Structured rows remain JSON evidence, not silently coerced to numeric tensors.
        serial = json.dumps(_json_safe(row), ensure_ascii=False, sort_keys=True)
        if len(serial) < 2:
            return None
        return "text", (serial + "\n").encode("utf-8"), "application/json", {"source_lane": lane, "representation": "structured_metadata_text"}
    # Text-only metadata/captions are staged as text, never mislabeled as a
    # native image/audio/video/spatial payload merely because of their source lane.
    text_modality = modality if modality in {"text", "code", "mathematics", "biological_sequences", "documents"} else "text"
    media_type = "text/x-source-code" if text_modality == "code" else "text/plain"
    return text_modality, text.encode("utf-8"), media_type, {
        "source_lane": lane,
        "representation": "native_text" if text_modality == modality else "text_metadata_or_caption",
    }


def ingest_hf_payload_candidates(
    discovery_report_path: str | Path,
    *,
    output_dir: str | Path,
    max_datasets: int = 12,
    rows_per_dataset: int = 8,
    source_timeout_seconds: int = 30,
    token: str | None = None,
) -> dict[str, Any]:
    """Stream bounded examples from permissive, public Hub datasets into pending staging."""
    if not 1 <= max_datasets <= 40 or not 1 <= rows_per_dataset <= 100:
        raise HFPayloadIngestError("max_datasets must be 1..40 and rows_per_dataset 1..100.")
    if not 5 <= source_timeout_seconds <= 300:
        raise HFPayloadIngestError("source_timeout_seconds must be 5..300.")
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise HFPayloadIngestError("Per-source timeout requires a platform with interval timers.")
    def _source_timeout(_signum, _frame):
        raise TimeoutError(f"Source exceeded {source_timeout_seconds}s staging deadline.")
    previous_handler = signal.signal(signal.SIGALRM, _source_timeout)
    try:
        report = json.loads(Path(discovery_report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HFPayloadIngestError(f"Cannot read discovery report: {exc}") from exc
    lanes = report.get("lanes") if isinstance(report, dict) else None
    if not isinstance(lanes, list):
        raise HFPayloadIngestError("Discovery report must contain lanes.")

    import datasets
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    hub = HfApi(token=token or os.environ.get("HF_TOKEN") or None)
    root = Path(output_dir)
    staging = root / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    visited: set[str] = set()

    # Select candidates round-robin across lanes so a popular early lane cannot
    # consume the bounded dataset budget before specialist modalities are reached.
    by_lane: dict[str, list[dict[str, Any]]] = {}
    for lane_item in lanes:
        lane_name = lane_item.get("lane")
        if not isinstance(lane_name, str) or not lane_name:
            continue
        bucket = by_lane.setdefault(lane_name, [])
        for candidate in lane_item.get("candidates", []):
            if isinstance(candidate, dict) and candidate.get("training_candidate") is True:
                bucket.append(candidate)
    for bucket in by_lane.values():
        bucket.sort(key=lambda item: (
            item.get("source") != "curated_seed",
            -(item.get("downloads") if isinstance(item.get("downloads"), (int, float)) else 0),
            str(item.get("repo_id", "")),
        ))
    ordered: list[tuple[str, dict[str, Any]]] = []
    max_depth = max((len(bucket) for bucket in by_lane.values()), default=0)
    for depth in range(max_depth):
        for lane_name in sorted(by_lane):
            bucket = by_lane[lane_name]
            if depth < len(bucket):
                ordered.append((lane_name, bucket[depth]))

    for lane_name, candidate in ordered:
        repo_id = candidate.get("repo_id")
        if len(visited) >= max_datasets:
            break
        if not isinstance(repo_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id) or repo_id in visited:
            continue
        visited.add(repo_id)
        outcome = {"dataset_id": repo_id, "lane": lane_name, "status": "pending", "rows_staged": 0}
        try:
            signal.setitimer(signal.ITIMER_REAL, source_timeout_seconds)
            info = hub.dataset_info(repo_id)
            revision = getattr(info, "sha", None)
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                outcome["status"] = "skipped_unpinned_revision"
                outcomes.append(outcome)
                continue
            if candidate.get("revision") and candidate["revision"] != revision:
                outcome["status"] = "skipped_revision_changed_since_discovery"
                outcomes.append(outcome)
                continue
            card = getattr(info, "cardData", None) or getattr(info, "card_data", None) or {}
            if not isinstance(card, dict):
                if hasattr(card, "to_dict"):
                    try:
                        card = card.to_dict()
                    except Exception:
                        card = {}
                elif hasattr(card, "items"):
                    try:
                        card = dict(card.items())
                    except Exception:
                        card = {}
                else:
                    card = {}
            readme = ""
            try:
                readme_path = hf_hub_download(
                    repo_id=repo_id, filename="README.md", repo_type="dataset",
                    revision=revision, token=token or os.environ.get("HF_TOKEN") or None,
                )
                readme = Path(readme_path).read_text(encoding="utf-8", errors="replace")[:200_000]
            except Exception:
                pass
            policy = classify_source_metadata(
                card.get("license"), readme,
                gated=bool(getattr(info, "gated", False)),
                private=bool(getattr(info, "private", False)),
            )
            outcome["license_policy"] = policy
            if not policy.get("training_candidate"):
                outcome["status"] = "skipped_license_or_access_policy"
                outcomes.append(outcome)
                continue
            auth_token = token or os.environ.get("HF_TOKEN") or None
            config_names = ["default"]
            get_configs = getattr(datasets, "get_dataset_config_names", None)
            if callable(get_configs):
                config_names = get_configs(
                    repo_id, revision=revision, token=auth_token,
                    trust_remote_code=False,
                ) or ["default"]
            preferred_configs = candidate.get("config_names", [])
            if isinstance(candidate.get("config_name"), str):
                preferred_configs = [candidate["config_name"], *preferred_configs]
            if not isinstance(preferred_configs, list):
                preferred_configs = []
            config_name = next(
                (name for name in preferred_configs if isinstance(name, str) and name in config_names),
                config_names[0],
            )
            get_splits = getattr(datasets, "get_dataset_split_names", None)
            split_names = ["train"]
            if callable(get_splits):
                split_names = get_splits(
                    repo_id, config_name=config_name, revision=revision,
                    token=auth_token, trust_remote_code=False,
                ) or []
            # Never silently stage validation/test data as training candidates.
            preferred_splits = ("train", "full", "all_data")
            selected_split = next((name for name in preferred_splits if name in split_names), None)
            if selected_split is None:
                outcome["status"] = "skipped_no_safe_source_split"
                outcome["available_splits"] = list(split_names)[:20]
                outcomes.append(outcome)
                continue
            outcome["config_name"] = config_name
            outcome["source_split"] = selected_split
            dataset = load_dataset(
                repo_id, name=config_name, split=selected_split, streaming=True,
                revision=revision, token=auth_token, trust_remote_code=False,
            )
            dataset = _disable_media_decoding(dataset, datasets)
            for index, row in enumerate(dataset):
                if index >= rows_per_dataset:
                    break
                if not isinstance(row, dict):
                    continue
                materialized = _materialize_row(row, str(lane_name))
                # Some Hub video datasets expose only a relative file_name in
                # their Parquet row; the actual MP4 lives beside metadata in
                # the pinned dataset repository. Fetch that exact file rather
                # than staging its caption as if it were video.
                if lane_name == "documents" and (
                    materialized is None or materialized[0] != "documents"
                ):
                    file_name = _document_file_name(row, repo_id, revision)
                    if file_name:
                        try:
                            local_document = hf_hub_download(
                                repo_id=repo_id, filename=file_name,
                                repo_type="dataset", revision=revision,
                                token=auth_token,
                            )
                            document_result = _document_payload({"path": local_document})
                            if document_result:
                                document_raw, document_type, document_metadata = document_result
                                materialized = ("documents", document_raw, document_type, {
                                    **document_metadata, "source_file_name": file_name,
                                })
                        except Exception:
                            pass
                if lane_name in {"video_motion", "real_time_streams"} and (
                    materialized is None or materialized[0] != "video"
                ):
                    file_name = _video_file_name(row, repo_id, revision)
                    if file_name:
                        try:
                            local_video = hf_hub_download(
                                repo_id=repo_id, filename=file_name,
                                repo_type="dataset", revision=revision,
                                token=auth_token,
                            )
                            video_result = _video_payload({"path": local_video})
                            if video_result:
                                video_raw, video_type = video_result
                                materialized = (
                                    "video", video_raw, video_type,
                                    {"encoded_bytes": len(video_raw), "source_file_name": file_name},
                                )
                        except Exception:
                            pass
                if materialized is None:
                    continue
                modality, raw, media_type, metadata = materialized
                digest = hashlib.sha256(raw).hexdigest()
                sample_id = f"hf-{hashlib.sha256(f'{repo_id}@{revision}:{index}:{digest}'.encode()).hexdigest()[:24]}"
                filename = f"{sample_id}.bin" if media_type.startswith(("image/", "audio/", "video/")) or media_type in ("application/x-midi", "application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document") else f"{sample_id}.txt"
                (staging / filename).write_bytes(raw)
                records.append({
                    "sample_id": sample_id,
                    "source_id": f"huggingface:{repo_id}@{revision}",
                    "modality": modality,
                    "artifact_ref": filename,
                    "media_type": media_type,
                    "content_sha256": digest,
                    "metadata": {
                        **metadata,
                        "source_lane": lane_name,
                        "source_repo": repo_id,
                        "source_revision": revision,
                        "license_claim": policy.get("license"),
                        "rights_status": "pending",
                        "privacy_status": "not_independently_reviewed",
                        "quality_status": "not_independently_reviewed",
                        "training_status": "not_approved",
                    },
                })
                outcome["rows_staged"] += 1
            outcome["status"] = "staged_pending_review" if outcome["rows_staged"] else "no_supported_rows"
        except Exception as exc:
            outcome["status"] = "source_timeout" if isinstance(exc, TimeoutError) else "source_or_format_error"
            outcome["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        outcomes.append(outcome)

    signal.signal(signal.SIGALRM, previous_handler)

    manifest = {
        "schema_version": 1,
        "purpose": "aurora_multimodal_candidate_staging",
        "records": records,
        "training_approved": False,
        "training_started": False,
        "weights_changed": False,
        "policy": {
            "metadata_allowlist_only": True,
            "revision_pinned": True,
            "remote_dataset_code_enabled": False,
            "payloads_materialized": True,
            "rights_status": "pending",
            "note": "Permissive metadata screening is a discovery filter, not legal clearance. Samples must pass privacy, quality, AAIA, split and exact-sample rights gates before training.",
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "schema_version": 1,
        "datasets_attempted": len(outcomes),
        "datasets_staged": sum(item["rows_staged"] > 0 for item in outcomes),
        "samples_staged": len(records),
        "outcomes": outcomes,
        "training_approved": False,
        "training_started": False,
        "weights_changed": False,
        "files": {"manifest": str(root / "manifest.json"), "staging_root": str(staging)},
    }
    (root / "ingest-report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
