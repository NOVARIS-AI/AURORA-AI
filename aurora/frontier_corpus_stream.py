"""Bounded streaming intake for AURORA's open-world capability corpus.

Uses Hugging Face Datasets streaming so source shards are not bulk-downloaded.
Every staged row keeps dataset revision, split, source URL and a content hash.
This is corpus staging, not automatic legal clearance or model training.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


class FrontierStreamError(ValueError):
    """Invalid streaming corpus configuration or source record."""


_SECRET = re.compile(r"(?:password|secret|api[_-]?key|access[_-]?token|authorization)", re.I)
_MEDIA = re.compile(r"(image|audio|video|frame|media|sound|speech)", re.I)


def _safe_value(value: Any, *, depth: int = 0) -> Any:
    """Convert a streamed feature to bounded JSON without embedding binary payloads."""
    if depth > 8:
        return "[MAX_DEPTH]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:50_000] + ("[TRUNCATED]" if len(value) > 50_000 else "")
    if isinstance(value, bytes):
        return {"_aurora_binary_omitted": True, "byte_length": len(value),
                "sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, dict):
        out = {}
        for key, item in list(value.items())[:200]:
            name = str(key)[:200]
            if _SECRET.search(name):
                out[name] = "[REDACTED]"
            else:
                out[name] = _safe_value(item, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_safe_value(item, depth=depth + 1) for item in value[:500]]
    # PIL images, numpy arrays, torch tensors and decoder objects are deliberately
    # represented by metadata only; media-specific materializers are separate lanes.
    if hasattr(value, "shape"):
        return {"_aurora_array_omitted": True, "shape": list(value.shape),
                "dtype": str(getattr(value, "dtype", "unknown"))}
    if hasattr(value, "size") and hasattr(value, "mode"):
        return {"_aurora_image_omitted": True, "size": list(value.size),
                "mode": str(value.mode)}
    return str(value)[:2000]


def _load_stream(source: dict[str, Any]) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise FrontierStreamError(
            'Install the optional corpus dependency with: pip install -e ".[corpus]"'
        ) from exc
    path = source.get("path")
    if not isinstance(path, str) or not path.strip():
        raise FrontierStreamError("Each source requires a Hugging Face dataset path.")
    kwargs: dict[str, Any] = {
        "path": path,
        "split": source.get("split", "train"),
        "streaming": True,
        "token": os.environ.get("HF_TOKEN") or None,
    }
    if source.get("config"):
        kwargs["name"] = source["config"]
    try:
        return load_dataset(**kwargs)
    except Exception as exc:
        raise FrontierStreamError(f"Cannot open streaming source {path}: {exc}") from exc


def stream_frontier_corpus(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    max_rows_per_source: int = 100,
    max_sources: int = 100,
    max_total_rows: int = 10_000,
) -> dict[str, Any]:
    """Stage bounded streaming rows from all configured capability families."""
    if not 1 <= max_rows_per_source <= 100_000:
        raise FrontierStreamError("max_rows_per_source must be between 1 and 100000.")
    if not 1 <= max_total_rows <= 1_000_000:
        raise FrontierStreamError("max_total_rows must be between 1 and 1000000.")
    if not 1 <= max_sources <= 500:
        raise FrontierStreamError("max_sources must be between 1 and 500.")
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrontierStreamError(f"Cannot read source configuration: {exc}") from exc
    sources = config.get("streaming_sources") if isinstance(config, dict) else None
    if not isinstance(sources, list):
        raise FrontierStreamError("Config must contain a streaming_sources list.")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    for source in sources:
        if len(records) >= max_total_rows or len(outcomes) >= max_sources:
            break
        if not isinstance(source, dict) or source.get("enabled", True) is False:
            continue
        dataset_id = source.get("path")
        family = source.get("family", "unclassified")
        outcome = {"dataset_id": dataset_id, "family": family, "status": "pending",
                   "rows_staged": 0, "error": None}
        try:
            stream = _load_stream(source)
            revision = str(source.get("revision") or "hub-resolved-at-run-time")
            split = str(source.get("split") or "train")
            source_limit = min(max_rows_per_source, max_total_rows - len(records))
            for index, row in enumerate(stream):
                if index >= source_limit:
                    break
                safe = _safe_value(dict(row))
                encoded = json.dumps(safe, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")
                digest = hashlib.sha256(encoded).hexdigest()
                sample_id = f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', str(dataset_id))}-{index}-{digest[:12]}"
                filename = sample_id + ".json"
                (root / filename).write_bytes(encoded + b"\n")
                records.append({
                    "sample_id": sample_id,
                    "source_id": f"huggingface:{dataset_id}@{revision}",
                    "family": family,
                    "modalities": source.get("modalities", []),
                    "task_types": source.get("task_types", []),
                    "artifact_ref": filename,
                    "content_sha256": digest,
                    "source_context": {
                        "provider": "huggingface_datasets_streaming",
                        "dataset_id": dataset_id,
                        "dataset_url": f"https://huggingface.co/datasets/{dataset_id}",
                        "revision": revision,
                        "split": split,
                        "row_index": index,
                        "license_claim": source.get("license_claim"),
                        "rights_status": "pending",
                        "privacy_status": "not_independently_reviewed",
                        "quality_status": "not_independently_reviewed",
                        "training_status": "not_approved",
                    },
                })
                outcome["rows_staged"] += 1
            outcome["status"] = "staged" if outcome["rows_staged"] else "empty"
        except Exception as exc:
            outcome["status"] = "source_error"
            outcome["error"] = str(exc)[:1000]
        outcomes.append(outcome)

    created = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": 1,
        "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "created_at": created,
        "records": records,
        "training_approved": False,
        "training_started": False,
    }
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "created_at": created,
        "sources_configured": len(sources),
        "sources_disabled": sum(1 for item in sources if isinstance(item, dict) and item.get("enabled", True) is False),
        "sources_attempted": len(outcomes),
        "sources_staged": sum(item["status"] == "staged" for item in outcomes),
        "rows_staged": len(records),
        "row_limit": max_total_rows,
        "row_limit_reached": len(records) >= max_total_rows,
        "outcomes": outcomes,
        "manifest": str(root / "manifest.json"),
        "policy": {
            "streaming_enabled": True,
            "bulk_download": False,
            "max_rows_per_source": max_rows_per_source,
            "max_total_rows": max_total_rows,
            "binary_media_materialized": False,
            "source_revision_must_be_pinned_for_reproduction": True,
            "disabled_catalogue_entries_are_not_attempted": True,
            "rights_privacy_quality_review_required_before_training": True,
            "training_started": False,
            "weights_changed": False,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
