"""Metadata-only discovery of multimodal Hugging Face dataset candidates.

This inventories candidate sources across modalities. It does not download media,
stage samples, verify rights, or approve training.
"""
from __future__ import annotations

import json
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.dataset_discovery import DatasetDiscoveryError, _request_json, HF_API, HF_DATASETS_SERVER

DEFAULT_SEARCHES = {
    "text": ["multilingual text", "educational text", "Wikipedia", "books dataset"],
    "code": ["source code", "programming code"],
    "mathematics": ["mathematics reasoning", "math expressions"],
    "images": ["image classification", "image captioning"],
    "audio": ["audio classification", "environmental audio"],
    "speech": ["speech recognition", "multilingual speech"],
    "music": ["music audio", "music transcription"],
    "video": ["video understanding", "video captioning"],
    "tables": ["tabular dataset", "structured data"],
    "sensor_timeseries": ["time series", "sensor data"],
    "geospatial": ["geospatial", "geographic data"],
    "biological_sequences": ["protein sequences", "DNA sequences"],
    "scientific_data": ["scientific dataset", "physics data"],
    "3d_geometry": ["3D point cloud", "3D object"],
}

FEATURE_HINTS = {
    "images": {"image", "images", "pixel_values"},
    "audio": {"audio", "audio_filepath", "sound"},
    "speech": {"audio", "sentence", "transcript", "text"},
    "video": {"video", "frames", "clip"},
    "tables": {"float", "int", "number", "value"},
    "geospatial": {"geometry", "coordinates", "geo"},
    "biological_sequences": {"sequence", "amino_acid", "nucleotide"},
    "3d_geometry": {"point_cloud", "mesh", "vertices", "points"},
}
TAG_HINTS = {
    "images": ("image", "vision", "image-classification", "image-to-text"),
    "audio": ("audio", "audio-classification"),
    "speech": ("automatic-speech-recognition", "speech", "asr"),
    "music": ("music", "audio"),
    "video": ("video",),
    "code": ("code", "programming"),
    "mathematics": ("math",),
    "tables": ("tabular", "table"),
    "sensor_timeseries": ("time-series", "timeseries", "sensor"),
    "geospatial": ("geospatial", "geography"),
    "biological_sequences": ("biology", "protein", "dna", "genomics"),
    "3d_geometry": ("3d", "point-cloud"),
    "scientific_data": ("science", "scientific"),
}


class ModalityDiscoveryError(ValueError):
    """Raised when modality discovery inputs or limits are invalid."""


def _feature_names(info_payload: Any) -> list[str]:
    names: set[str] = set()
    if not isinstance(info_payload, dict):
        return []
    dataset_info = info_payload.get("dataset_info", {})
    if isinstance(dataset_info, dict):
        for config in dataset_info.values():
            if not isinstance(config, dict):
                continue
            features = config.get("features", {})
            if isinstance(features, dict):
                names.update(str(name).lower() for name in features)
            elif isinstance(features, list):
                names.update(str(item.get("name", "")).lower() for item in features if isinstance(item, dict))
    return sorted(name for name in names if name)


def _infer_modalities(tags: list[str], feature_names: list[str], task_categories: list[str]) -> list[str]:
    normalized_tags = [str(tag).lower() for tag in tags]
    normalized_features = [str(name).lower() for name in feature_names]
    normalized_tasks = [str(task).lower() for task in task_categories]
    combined = normalized_tags + normalized_tasks
    found: set[str] = set()
    for modality, hints in TAG_HINTS.items():
        if any(any(hint in value for hint in hints) for value in combined):
            found.add(modality)
    for modality, hints in FEATURE_HINTS.items():
        if any(any(hint in value for hint in hints) for value in normalized_features):
            found.add(modality)
    if any("text" in value or "language" in value for value in combined):
        found.add("text")
    if not found:
        found.add("unclassified")
    return sorted(found)


def discover_modality_candidates(
    output_path: str | Path,
    *,
    searches: dict[str, list[str]] | None = None,
    max_datasets: int = 24,
    per_search: int = 3,
    pause_seconds: float = 0.2,
) -> dict[str, Any]:
    """Search public Hub metadata for a balanced multimodal candidate inventory."""
    if not 1 <= max_datasets <= 60:
        raise ModalityDiscoveryError("max_datasets must be between 1 and 60.")
    if not 1 <= per_search <= 5:
        raise ModalityDiscoveryError("per_search must be between 1 and 5.")
    if not 0 <= pause_seconds <= 5:
        raise ModalityDiscoveryError("pause_seconds must be between 0 and 5.")
    plan = searches or DEFAULT_SEARCHES
    if not isinstance(plan, dict) or not plan:
        raise ModalityDiscoveryError("search plan must be a non-empty modality-to-terms object.")

    candidates: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    query_count = 0
    for modality, terms in plan.items():
        if not isinstance(modality, str) or not isinstance(terms, list) or not terms:
            raise ModalityDiscoveryError("Each search plan entry needs a modality and non-empty term list.")
        for term in terms:
            if not isinstance(term, str) or not term.strip():
                raise ModalityDiscoveryError("Search terms must be non-empty strings.")
            query_count += 1
            params = urllib.parse.urlencode({"search": term, "limit": per_search, "sort": "downloads", "direction": "-1"})
            try:
                payload = _request_json(f"{HF_API}/api/datasets?{params}")
                if not isinstance(payload, list):
                    raise DatasetDiscoveryError("Dataset search response was not a list.")
                for item in payload:
                    dataset_id = item.get("id") if isinstance(item, dict) else None
                    if isinstance(dataset_id, str):
                        entry = candidates.setdefault(dataset_id, {"dataset_id": dataset_id, "matched_queries": [], "search_modalities": []})
                        entry["matched_queries"].append(term)
                        entry["search_modalities"].append(modality)
            except DatasetDiscoveryError as exc:
                errors.append({"modality": modality, "query": term, "error": str(exc)})
            if pause_seconds:
                time.sleep(pause_seconds)
            # Keep scanning all modality searches so early text hits do not crowd out audio/video.
    # Round-robin candidate selection prevents text-heavy searches from filling
    # the inventory before audio, image, video and scientific sources are considered.
    ordered_ids: list[str] = []
    for round_index in range(max((len(x.get("search_modalities", [])) for x in candidates.values()), default=0) + 1):
        for modality in plan:
            matches = [
                dataset_id for dataset_id, item in candidates.items()
                if modality in item["search_modalities"]
            ]
            if round_index < len(matches) and matches[round_index] not in ordered_ids:
                ordered_ids.append(matches[round_index])
            if len(ordered_ids) >= max_datasets:
                break
        if len(ordered_ids) >= max_datasets:
            break

    records: list[dict[str, Any]] = []
    for dataset_id in ordered_ids:
        candidate = candidates[dataset_id]
        record: dict[str, Any] = {
            **candidate,
            "dataset_url": f"https://huggingface.co/datasets/{dataset_id}",
            "metadata_status": "pending",
            "license_claimed_by_card": None,
            "revision_or_version": "unknown",
            "tags": [],
            "feature_names": [],
            "inferred_modalities": sorted(set(candidate["search_modalities"])),
            "rights_status": "pending",
            "privacy_status": "pending",
            "training_approved": False,
        }
        try:
            encoded = urllib.parse.quote(dataset_id, safe="/")
            metadata = _request_json(f"{HF_API}/api/datasets/{encoded}")
            if not isinstance(metadata, dict) or metadata.get("id") != dataset_id:
                raise DatasetDiscoveryError("Dataset metadata identity mismatch.")
            card = metadata.get("cardData") if isinstance(metadata.get("cardData"), dict) else {}
            info_query = urllib.parse.urlencode({"dataset": dataset_id})
            info = _request_json(f"{HF_DATASETS_SERVER}/info?{info_query}")
            tags = metadata.get("tags", []) if isinstance(metadata.get("tags"), list) else []
            features = _feature_names(info)
            tasks = card.get("task_categories", []) if isinstance(card.get("task_categories"), list) else []
            record.update({
                "metadata_status": "captured",
                "license_claimed_by_card": card.get("license"),
                "revision_or_version": metadata.get("sha") or metadata.get("lastModified") or "version_not_pinned",
                "last_modified": metadata.get("lastModified"),
                "downloads": metadata.get("downloads"),
                "tags": tags[:100],
                "card_language": card.get("language"),
                "task_categories": tasks,
                "feature_names": features[:200],
                "inferred_modalities": sorted(set(_infer_modalities(tags, features, tasks) + candidate["search_modalities"])),
            })
        except DatasetDiscoveryError as exc:
            record["metadata_error"] = str(exc)
        records.append(record)

    counts: dict[str, int] = {}
    for record in records:
        for modality in record["inferred_modalities"]:
            counts[modality] = counts.get(modality, 0) + 1
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_MULTIMODAL_SOURCE_DISCOVERY_V1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "query_count": query_count,
        "candidate_count": len(records),
        "metadata_captured": sum(record["metadata_status"] == "captured" for record in records),
        "modality_candidate_counts": counts,
        "candidates": records,
        "search_errors": errors,
        "policy": {
            "metadata_only": True,
            "media_downloaded": False,
            "raw_samples_staged": False,
            "dataset_card_license_is_only_a_claim": True,
            "upstream_item_rights_review_required": True,
            "privacy_review_required": True,
            "training_approved": False,
            "training_started": False,
            "weights_changed": False,
        },
        "next_stage": "Select a specific dataset release, inspect its terms and upstream rights, then use the exact-sample intake and rights gates before training.",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
