"""Bounded streaming intake for AURORA's open-world capability corpus.

Uses Hugging Face Datasets streaming so source shards are not bulk-downloaded.
Every staged row keeps dataset revision, split, source URL and a content hash.
This is corpus staging, not automatic legal clearance or model training.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from aurora.source_policy import classify_source_license


def _close_stream(iterator: Any) -> None:
    """Best-effort close of a streaming iterator and its background readers."""
    close = getattr(iterator, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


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


def _collect_media_references(row: dict[str, Any], declared_modalities: list[str]) -> list[dict[str, Any]]:
    """Extract safe media references without copying or decoding payloads."""
    found: list[dict[str, Any]] = []
    media_names = ("image", "images", "audio", "video", "frame", "frames", "media", "file", "path")
    def walk(value: Any, key_path: str, depth: int = 0) -> None:
        if depth > 8 or len(found) >= 100:
            return
        if isinstance(value, dict):
            kind = next((m for m in ("video", "audio", "image") if m in key_path.lower()), None)
            path_value = value.get("path") or value.get("url") or value.get("uri")
            raw = value.get("bytes")
            if kind and isinstance(path_value, str):
                if path_value.startswith(("https://", "http://")):
                    found.append({"modality": kind, "field": key_path, "reference": path_value[:2000], "reference_type": "remote_url"})
                else:
                    found.append({"modality": kind, "field": key_path, "reference": None, "reference_type": "local_path_omitted"})
            elif kind and isinstance(raw, bytes):
                found.append({"modality": kind, "field": key_path, "reference": None, "reference_type": "inline_payload_omitted", "byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            for key, item in value.items():
                walk(item, (key_path + "." if key_path else "") + str(key), depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value[:100]):
                walk(item, key_path + "[" + str(index) + "]", depth + 1)
        elif isinstance(value, bytes) and any(token in key_path.lower() for token in media_names):
            kind = next((m for m in ("video", "audio", "image") if m in key_path.lower()), "media")
            found.append({"modality": kind, "field": key_path, "reference": None, "reference_type": "inline_payload_omitted", "byte_length": len(value), "sha256": hashlib.sha256(value).hexdigest()})
    for key, value in row.items():
        if any(token in str(key).lower() for token in media_names):
            walk(value, str(key))
    observed = {item["modality"] for item in found}
    for modality in declared_modalities:
        if modality in {"image", "audio", "video"} and modality not in observed:
            found.append({"modality": modality, "reference": None, "reference_type": "metadata_only"})
    return found

def _load_stream(source: dict[str, Any]) -> Iterable[dict[str, Any]]:
    # Conservative native-reader settings for bounded CI streaming.
    os.environ.setdefault("PYARROW_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise FrontierStreamError(
            'Install the optional corpus dependency with: pip install -e ".[corpus]"'
        ) from exc
    path = source.get("path")
    if not isinstance(path, str) or not path.strip():
        raise FrontierStreamError("Each source requires a Hugging Face dataset path.")
    token = os.environ.get("HF_TOKEN") or None
    try:
        from huggingface_hub import HfApi
        requested_revision = source.get("revision") or None
        info = HfApi(token=token).dataset_info(path, revision=requested_revision)
        resolved_revision = getattr(info, "sha", None)
        if not isinstance(resolved_revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", resolved_revision):
            raise FrontierStreamError(f"Hub did not return an immutable commit SHA for {path}.")
        source["_resolved_revision"] = resolved_revision.lower()
    except FrontierStreamError:
        raise
    except Exception as exc:
        raise FrontierStreamError(f"Cannot resolve immutable dataset revision for {path}: {exc}") from exc
    kwargs: dict[str, Any] = {
        "path": path,
        "split": source.get("split", "train"),
        "streaming": True,
        "token": token,
        "revision": source["_resolved_revision"],
    }
    if source.get("config"):
        kwargs["name"] = source["config"]
    try:
        dataset = load_dataset(**kwargs)
        # Keep audio/video columns as lazy path/byte references. Decoding every
        # media object during metadata staging can trigger unnecessary downloads
        # and native decoder/thread shutdown problems.
        try:
            from datasets import Audio, Video
            for column, feature in (getattr(dataset, "features", None) or {}).items():
                feature_name = type(feature).__name__.lower()
                if feature_name == "audio":
                    dataset = dataset.cast_column(column, Audio(decode=False))
                elif feature_name == "video":
                    dataset = dataset.cast_column(column, Video(decode=False))
        except (ImportError, AttributeError, TypeError, ValueError):
            pass

        # Preserve image bytes as lazy references; never decode/write them here.
        try:
            from datasets import Image as HFImage, Sequence as HFSequence
            for column, feature in (getattr(dataset, "features", None) or {}).items():
                feature_name = type(feature).__name__.lower()
                nested = getattr(feature, "feature", None)
                if feature_name == "image":
                    lazy_feature = HFImage(decode=False)
                elif nested is not None and type(nested).__name__.lower() == "image":
                    try:
                        lazy_feature = type(feature)(feature=HFImage(decode=False),
                                                     length=getattr(feature, "length", -1))
                    except TypeError:
                        lazy_feature = type(feature)(feature=HFImage(decode=False))
                else:
                    continue
                dataset = dataset.cast_column(column, lazy_feature)
        except (ImportError, AttributeError, TypeError, ValueError):
            pass
        return dataset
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
    """Stage a bounded, round-robin sample and report actual coverage."""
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
    active: list[dict[str, Any]] = []
    disabled_count = sum(1 for item in sources if isinstance(item, dict) and item.get("enabled", True) is False)

    for source in sources:
        if len(active) >= max_sources:
            break
        if not isinstance(source, dict) or source.get("enabled", True) is False:
            continue
        dataset_id = source.get("path")
        family = source.get("family", "unclassified")
        license_result = classify_source_license(source.get("license_claim"))
        outcome = {"dataset_id": dataset_id, "family": family,
                   "modalities": list(source.get("modalities") or []),
                   "license": license_result["license"],
                   "training_candidate": license_result["training_candidate"],
                   "training_exclusion_reason": license_result["reason"],
                   "status": "pending", "row_offset": source.get("row_offset", 0),
                   "rows_staged": 0, "error": None}
        outcomes.append(outcome)
        try:
            row_offset = source.get("row_offset", 0)
            if isinstance(row_offset, bool) or not isinstance(row_offset, int) or not 0 <= row_offset <= 1_000_000:
                raise FrontierStreamError("row_offset must be an integer between 0 and 1000000.")
            iterator = iter(_load_stream(source))
            exhausted = False
            for _ in range(row_offset):
                try:
                    next(iterator)
                except StopIteration:
                    exhausted = True
                    break
            if exhausted:
                outcome["status"] = "empty"
                outcome["error"] = "Source ended before the configured row_offset."
                _close_stream(iterator)
                gc.collect()
                continue
            active.append({"source": source, "iterator": iterator,
                           "outcome": outcome, "row_offset": row_offset,
                           "license_result": license_result,
                           "revision": str(source.get("_resolved_revision") or source.get("revision") or "unresolved-test-adapter"),
                           "split": str(source.get("split") or "train")})
        except Exception as exc:
            outcome["status"] = "source_error"
            outcome["error"] = str(exc)[:1000]

    # Round-robin sampling prevents early large sources from starving later
    # modalities and capability families when the global cap is reached.
    while active and len(records) < max_total_rows:
        next_active = []
        for state in active:
            if len(records) >= max_total_rows:
                next_active.append(state)
                continue
            source, outcome = state["source"], state["outcome"]
            license_result = state["license_result"]
            if outcome["rows_staged"] >= max_rows_per_source:
                outcome["status"] = "staged" if outcome["rows_staged"] else "empty"
                _close_stream(state["iterator"])
                gc.collect()
                continue
            try:
                row = next(state["iterator"])
            except StopIteration:
                outcome["status"] = "staged" if outcome["rows_staged"] else "empty"
                _close_stream(state["iterator"])
                continue
            except Exception as exc:
                outcome["status"] = "source_error"
                outcome["error"] = str(exc)[:1000]
                _close_stream(state["iterator"])
                continue

            index = state["row_offset"] + outcome["rows_staged"]
            dataset_id = source.get("path")
            raw_row = dict(row)
            safe = _safe_value(raw_row)
            media_assets = _collect_media_references(raw_row, list(source.get("modalities") or []))
            encoded = json.dumps(safe, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")).encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()
            sample_id = f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', str(dataset_id))}-{index}-{digest[:12]}"
            filename = sample_id + ".json"
            (root / filename).write_bytes(encoded + b"\n")
            records.append({
                "sample_id": sample_id,
                "source_id": f"huggingface:{dataset_id}@{state['revision']}",
                "family": state["source"].get("family", "unclassified"),
                "modalities": state["source"].get("modalities", []),
                "task_types": state["source"].get("task_types", []),
                "artifact_ref": filename,
                "content_sha256": digest,
                "media_assets": media_assets,
                "media_payload_status": ("reference_only" if any(x.get("reference_type") in {"remote_url", "local_path_omitted"} for x in media_assets) else "metadata_only" if media_assets else "not_present"),
                "source_context": {
                    "provider": "huggingface_datasets_streaming",
                    "dataset_id": dataset_id,
                    "dataset_config": source.get("config"),
                    "dataset_url": f"https://huggingface.co/datasets/{dataset_id}",
                    "revision": state["revision"],
                    "split": state["split"],
                    "row_index": index,
                    "license_claim": source.get("license_claim"),
                    "license_policy": license_result,
                    "training_candidate": license_result["training_candidate"],
                    "rights_status": "not_established",
                    "privacy_status": "not_independently_reviewed",
                    "quality_status": "not_independently_reviewed",
                    "training_status": "not_approved",
                },
            })
            outcome["rows_staged"] += 1
            if len(records) % 25 == 0:
                gc.collect()
            next_active.append(state)
        active = next_active

    for state in active:
        outcome = state["outcome"]
        if outcome["status"] == "pending":
            outcome["status"] = "staged" if outcome["rows_staged"] else "empty"
        _close_stream(state["iterator"])
    gc.collect()

    family_counts: dict[str, int] = {}
    modality_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for record in records:
        family = str(record.get("family") or "unclassified")
        family_counts[family] = family_counts.get(family, 0) + 1
        source_id = str(record.get("source_context", {}).get("dataset_id") or "unknown")
        source_counts[source_id] = source_counts.get(source_id, 0) + 1
        for modality in set(record.get("modalities") or []):
            modality_counts[str(modality)] = modality_counts.get(str(modality), 0) + 1

    created = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": 1, "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "created_at": created, "records": records,
        "training_approved": False, "training_started": False,
    }
    report = {
        "schema_version": 2, "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "created_at": created, "sources_configured": len(sources),
        "sources_disabled": disabled_count, "sources_attempted": len(outcomes),
        "sources_staged": sum(item["status"] == "staged" for item in outcomes),
        "sources_training_candidates": sum(item["training_candidate"] for item in outcomes),
        "sources_excluded_from_training": sum(not item["training_candidate"] for item in outcomes),
        "rows_staged": len(records), "row_limit": max_total_rows,
        "row_limit_reached": len(records) >= max_total_rows,
        "coverage": {"by_capability_family": family_counts,
                     "by_modality": modality_counts, "by_source": source_counts,
                     "families_covered": sorted(family_counts),
                     "modalities_covered": sorted(modality_counts)},
        "outcomes": outcomes, "manifest": str(root / "manifest.json"),
        "policy": {
            "streaming_enabled": True, "bulk_download": False,
            "max_rows_per_source": max_rows_per_source,
            "max_total_rows": max_total_rows,
            "sampling_strategy": "round_robin_across_sources",
            "binary_media_materialized": False,
            "source_revision_must_be_pinned_for_reproduction": True,
            "disabled_catalogue_entries_are_not_attempted": True,
            "license_filter": "automatic_exact_allowlist",
            "training_candidate_sources": sum(item["training_candidate"] for item in outcomes),
            "excluded_sources": sum(not item["training_candidate"] for item in outcomes),
            "rights_privacy_quality_review_required_before_training": True,
            "training_started": False, "weights_changed": False,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
