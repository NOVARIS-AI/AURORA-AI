"""Bounded real-sample ingestion from public Hugging Face dataset-viewer rows.

Rows are preserved as structured table records with source/revision provenance.
This does not fetch linked media binaries, grant rights, approve training, or train.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.dataset_discovery import (
    DatasetDiscoveryError,
    _dataset_metadata,
    _find_splits,
    _fetch_rows,
    _privacy_flags,
    _safe_id,
)
from aurora.modalities import validate_modality_record


class MultimodalSourceIngestError(ValueError):
    """Raised when bounded dataset-row ingestion configuration is invalid."""


def _bounded_json(value: Any, *, depth: int = 0) -> Any:
    """Keep row data JSON-safe and bounded; media links remain references, not downloads."""
    if depth > 6:
        return "[MAX_DEPTH]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) > 20_000:
            return value[:20_000] + "[TRUNCATED]"
        return value
    if isinstance(value, list):
        return [_bounded_json(item, depth=depth + 1) for item in value[:100]]
    if isinstance(value, dict):
        output = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 100:
                output["_aurora_truncated_fields"] = len(value) - 100
                break
            safe_key = str(key)[:200]
            if re.search(r"(?:^|_)(?:password|secret|api[_-]?key|access[_-]?token)(?:$|_)", safe_key, re.I):
                output[safe_key] = "[REDACTED_FIELD]"
            else:
                output[safe_key] = _bounded_json(item, depth=depth + 1)
        return output
    return str(value)[:1000]


def ingest_multimodal_dataset_rows(
    candidate_report_path: str | Path,
    *,
    output_dir: str | Path,
    max_datasets: int = 12,
    rows_per_dataset: int = 2,
    pause_seconds: float = 0.25,
) -> dict[str, Any]:
    """Fetch a small sample of structured rows from discovered modality candidates."""
    if not 1 <= max_datasets <= 24:
        raise MultimodalSourceIngestError("max_datasets must be between 1 and 24.")
    if not 1 <= rows_per_dataset <= 5:
        raise MultimodalSourceIngestError("rows_per_dataset must be between 1 and 5.")
    if not 0 <= pause_seconds <= 5:
        raise MultimodalSourceIngestError("pause_seconds must be between 0 and 5.")
    try:
        payload = json.loads(Path(candidate_report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MultimodalSourceIngestError(f"Cannot read multimodal candidate report: {exc}") from exc
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(candidates, list):
        raise MultimodalSourceIngestError("Candidate report must contain a candidates list.")

    root = Path(output_dir)
    staging = root / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    seen_datasets: set[str] = set()

    for candidate in candidates:
        if len(seen_datasets) >= max_datasets:
            break
        if not isinstance(candidate, dict):
            continue
        dataset_id = candidate.get("dataset_id")
        if not isinstance(dataset_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", dataset_id):
            continue
        if dataset_id in seen_datasets:
            continue
        seen_datasets.add(dataset_id)
        dataset_outcome: dict[str, Any] = {
            "dataset_id": dataset_id,
            "candidate_modalities": candidate.get("inferred_modalities", []),
            "status": "pending",
            "rows_requested": rows_per_dataset,
            "rows_staged": 0,
            "rows_quarantined": 0,
        }
        try:
            metadata = _dataset_metadata(dataset_id)
            revision = metadata.get("sha") or candidate.get("revision_or_version") or "unversioned"
            splits = _find_splits(dataset_id)
            if not splits:
                dataset_outcome.update({"status": "no_public_viewer_splits"})
                outcomes.append(dataset_outcome)
                continue
            selected = next((item for item in splits if item.get("split") == "train"), splits[0])
            config, split = str(selected["config"]), str(selected["split"])
            rows = _fetch_rows(dataset_id, config, split, rows_per_dataset)
            for row_index, row in enumerate(rows):
                bounded = _bounded_json(row)
                serialized = json.dumps(bounded, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                flags = _privacy_flags(serialized)
                if flags:
                    dataset_outcome["rows_quarantined"] += 1
                    continue
                sample_id = f"hfrow-{_safe_id(dataset_id)}-{row_index}"
                artifact_name = f"{sample_id}.json"
                raw = (serialized + "\n").encode("utf-8")
                (staging / artifact_name).write_bytes(raw)
                record = {
                    "sample_id": sample_id,
                    "source_id": f"huggingface:{dataset_id}@{revision}",
                    "modality": "tables",
                    "artifact_ref": artifact_name,
                    "media_type": "application/json",
                    "content_sha256": hashlib.sha256(raw).hexdigest(),
                    "metadata": {
                        "row_count": 1,
                        "columns": sorted(str(key) for key in bounded) or ["_empty_row"],
                    },
                    "source_context": {
                        "provider": "huggingface_dataset_viewer",
                        "dataset_id": dataset_id,
                        "dataset_url": f"https://huggingface.co/datasets/{dataset_id}",
                        "revision_or_version": revision,
                        "config": config,
                        "split": split,
                        "row_index": row_index,
                        "candidate_modalities": candidate.get("inferred_modalities", []),
                        "license_claimed_by_card": candidate.get("license_claimed_by_card"),
                        "rights_status": "pending",
                        "privacy_status": "pattern_scan_clear_not_comprehensive",
                        "truth_status": "unverified",
                        "media_policy": "linked_media_not_downloaded",
                    },
                }
                errors = validate_modality_record(record)
                if errors:
                    dataset_outcome["rows_quarantined"] += 1
                    continue
                records.append(record)
                dataset_outcome["rows_staged"] += 1
            dataset_outcome["status"] = "rows_staged" if dataset_outcome["rows_staged"] else "no_rows_staged"
            dataset_outcome["rows_received"] = len(rows)
        except DatasetDiscoveryError as exc:
            dataset_outcome.update({"status": "inspection_failed", "error": str(exc)[:1000]})
        outcomes.append(dataset_outcome)
        if pause_seconds:
            time.sleep(pause_seconds)

    manifest = {
        "schema_version": 1,
        "pipeline": "AURORA_HF_MULTIMODAL_ROW_INGEST_V1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "records": records,
        "training_approved": False,
        "training_started": False,
    }
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_HF_MULTIMODAL_ROW_INGEST_V1",
        "created_at": manifest["created_at"],
        "datasets_inspected": len(outcomes),
        "samples_staged": len(records),
        "samples_quarantined": sum(item["rows_quarantined"] for item in outcomes),
        "outcomes": outcomes,
        "files": {
            "manifest": str(root / "sample-manifest.json"),
            "staging_root": str(staging),
        },
        "policy": {
            "public_viewer_rows_only": True,
            "linked_media_downloaded": False,
            "dataset_card_license_is_not_rights_clearance": True,
            "rights_review": "pending",
            "privacy_scan_is_not_comprehensive": True,
            "training_approved": False,
            "training_started": False,
            "weights_changed": False,
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "sample-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "ingest-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
