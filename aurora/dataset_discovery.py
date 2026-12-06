"""Bounded Hugging Face dataset discovery, sample inspection, ADIPE and AAIA routing.

Discovery/review only: no full dataset downloads, training approval, or weight updates.
"""
from __future__ import annotations
import hashlib, json, re, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from aurora.data_intelligence import prepare_data_intelligence_batch
from aurora.learning_gate import build_learning_gate_report

HF_API = "https://huggingface.co"
HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
_TEXT_KEYS = {"text", "content", "sentence", "document", "question", "answer", "prompt", "completion", "transcript", "description"}
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_SECRET = re.compile(r"\b(?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*[^\s,;]{8,}", re.I)

class DatasetDiscoveryError(ValueError):
    """Raised when remote discovery or local staging cannot be completed safely."""

def _request_json(url: str, *, timeout: float = 15.0, max_bytes: int = 2_000_000) -> Any:
    parsed = urlparse(url)
    allowed_hosts = {"huggingface.co", "datasets-server.huggingface.co"}
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts or parsed.username or parsed.password:
        raise DatasetDiscoveryError("Only fixed, credential-free Hugging Face HTTPS endpoints are allowed.")
    request = urllib.request.Request(url, headers={"User-Agent": "AURORA-DatasetDiscovery/0.1", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            final = urlparse(response.geturl())
            if final.scheme != "https" or final.hostname not in allowed_hosts:
                raise DatasetDiscoveryError("Remote endpoint redirected outside approved Hugging Face hosts.")
            raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise DatasetDiscoveryError("Remote JSON response exceeded configured size limit.")
    except (OSError, urllib.error.URLError) as exc:
        raise DatasetDiscoveryError(f"Hugging Face request failed: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetDiscoveryError(f"Hugging Face returned invalid JSON: {exc}") from exc

def _privacy_flags(text: str) -> list[str]:
    flags = []
    if _EMAIL.search(text): flags.append("email_address_pattern")
    if _PHONE.search(text): flags.append("phone_number_pattern")
    if _SECRET.search(text): flags.append("possible_secret_or_credential")
    return flags

def _extract_text(value: Any, *, depth: int = 0) -> str:
    if depth > 3: return ""
    if isinstance(value, str): return value.strip()
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if str(key).lower() in _TEXT_KEYS and isinstance(item, str) and item.strip():
                parts.append(f"{key}: {item.strip()}")
            elif isinstance(item, (dict, list)):
                nested = _extract_text(item, depth=depth + 1)
                if nested: parts.append(nested)
        return "\n".join(parts)
    if isinstance(value, list):
        return "\n".join(filter(None, (_extract_text(item, depth=depth + 1) for item in value)))
    return ""

def _dataset_metadata(dataset_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", dataset_id):
        raise DatasetDiscoveryError(f"Invalid Hugging Face dataset identifier: {dataset_id!r}")
    metadata = _request_json(f"{HF_API}/api/datasets/{urllib.parse.quote(dataset_id, safe='/')}")
    if not isinstance(metadata, dict) or metadata.get("id") != dataset_id:
        raise DatasetDiscoveryError(f"Dataset metadata identity mismatch for {dataset_id}.")
    return metadata

def _find_splits(dataset_id: str) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"dataset": dataset_id})
    payload = _request_json(f"{HF_DATASETS_SERVER}/splits?{query}")
    splits = payload.get("splits", []) if isinstance(payload, dict) else []
    return [x for x in splits if isinstance(x, dict) and x.get("config") and x.get("split")]

def _fetch_rows(dataset_id: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"dataset": dataset_id, "config": config, "split": split, "offset": 0, "length": limit})
    payload = _request_json(f"{HF_DATASETS_SERVER}/rows?{query}", max_bytes=4_000_000)
    rows = payload.get("rows", []) if isinstance(payload, dict) else []
    return [x["row"] for x in rows[:limit] if isinstance(x, dict) and isinstance(x.get("row"), dict)]

def _safe_id(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")[:60] or "dataset"\n    suffix = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]\n    return f"{slug}-{suffix}"

def discover_and_prepare_datasets(catalog_path: str | Path, *, output_dir: str | Path,
    search_terms: list[str] | None = None, max_datasets: int = 4,
    sample_rows_per_dataset: int = 3, request_pause_seconds: float = 0.25) -> dict[str, Any]:
    """Discover dataset cards, inspect tiny samples and create blocked ADIPE/AAIA packs."""
    if not 1 <= max_datasets <= 12: raise DatasetDiscoveryError("max_datasets must be between 1 and 12.")
    if not 1 <= sample_rows_per_dataset <= 5: raise DatasetDiscoveryError("sample_rows_per_dataset must be between 1 and 5.")
    if not 0 <= request_pause_seconds <= 5: raise DatasetDiscoveryError("request_pause_seconds must be between 0 and 5.")
    try: catalog = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc: raise DatasetDiscoveryError(f"Cannot read resource catalogue: {exc}") from exc
    if not any(x.get("id") == "huggingface_hub" for x in catalog.get("datasets_and_archives", [])):
        raise DatasetDiscoveryError("Catalogue must include Hugging Face Datasets Hub.")
    terms = search_terms or ["multilingual text", "educational text", "code", "mathematics"]
    if not terms or any(not isinstance(x, str) or not x.strip() for x in terms):
        raise DatasetDiscoveryError("search_terms must contain non-empty strings.")
    out = Path(output_dir); staging = out / "staging"; staging.mkdir(parents=True, exist_ok=True)
    discovered: dict[str, dict[str, Any]] = {}; search_errors = []
    for term in terms:
        params = urllib.parse.urlencode({"search": term, "limit": min(10, max(2, max_datasets)), "sort": "downloads", "direction": "-1"})
        try:
            payload = _request_json(f"{HF_API}/api/datasets?{params}")
            if not isinstance(payload, list): raise DatasetDiscoveryError("Dataset search response was not a list.")
            for item in payload:
                if isinstance(item, dict) and isinstance(item.get("id"), str): discovered.setdefault(item["id"], item)
        except DatasetDiscoveryError as exc: search_errors.append({"query": term, "error": str(exc)})
        if request_pause_seconds: time.sleep(request_pause_seconds)
        if len(discovered) >= max_datasets: break
    selected = list(discovered.values())[:max_datasets]
    if not selected: raise DatasetDiscoveryError("No datasets discovered. Check network access or search terms.")
    dataset_records = []; sample_records = []; sample_results = []
    for result in selected:
        dataset_id = result["id"]; dataset_key = _safe_id(dataset_id)
        try:
            metadata = _dataset_metadata(dataset_id)
            card = metadata.get("cardData") if isinstance(metadata.get("cardData"), dict) else {}
            revision = metadata.get("sha") or metadata.get("lastModified") or "version_not_pinned"
            splits = _find_splits(dataset_id)
            info = {
                "dataset_id": dataset_id, "dataset_url": f"{HF_API}/datasets/{dataset_id}",
                "source_provider": "huggingface_hub", "revision_or_version": revision,
                "last_modified": metadata.get("lastModified"), "downloads": metadata.get("downloads"),
                "likes": metadata.get("likes"), "tags": metadata.get("tags", []),
                "license_claimed_by_card": card.get("license"), "card_language": card.get("language"),
                "card_task_categories": card.get("task_categories"), "card_size_categories": card.get("size_categories"),
                "card_description": str(metadata.get("description") or card.get("pretty_name") or "")[:4000],
                "splits_discovered": splits, "rights_review": "pending", "privacy_review": "pending",
                "quality_review": "pending", "training_approved": False,
                "metadata_capture_time": datetime.now(timezone.utc).isoformat(),
            }
            dataset_records.append(info)
            if not splits:
                sample_results.append({"dataset_id": dataset_id, "status": "no_viewer_splits_available"}); continue
            split_info = next((s for s in splits if s.get("split") == "train"), splits[0])
            rows = _fetch_rows(dataset_id, str(split_info["config"]), str(split_info["split"]), sample_rows_per_dataset)
            accepted = 0; quarantined = 0
            for row_index, row in enumerate(rows):
                text = _extract_text(row)
                if len(text) < 40:
                    sample_results.append({"dataset_id": dataset_id, "row_index": row_index, "status": "skipped_no_sufficient_text", "claim_status": "unverified_observation"}); continue
                flags = _privacy_flags(text)
                if flags:
                    quarantined += 1
                    sample_results.append({"dataset_id": dataset_id, "row_index": row_index, "status": "quarantined_privacy_review", "privacy_flags": flags, "claim_status": "unverified_observation"}); continue
                sample_id = f"hf-{dataset_key}-{row_index}"; artifact_name = f"{sample_id}.txt"; raw = text.encode("utf-8")
                (staging / artifact_name).write_bytes(raw)
                sample_records.append({
                    "sample_id": sample_id, "source_id": f"huggingface:{dataset_id}@{revision}",
                    "modality": "text", "artifact_ref": artifact_name, "media_type": "text/plain",
                    "content_sha256": hashlib.sha256(raw).hexdigest(), "metadata": {"encoding": "utf-8"},
                    "source_context": {
                        "dataset_id": dataset_id, "dataset_url": info["dataset_url"], "revision_or_version": revision,
                        "config": split_info["config"], "split": split_info["split"], "row_index": row_index,
                        "source_provider": "huggingface_hub", "license_claimed_by_card": card.get("license"),
                        "rights_review": "pending", "privacy_review": "heuristic_patterns_clear_human_review_pending",
                        "claim_status": "unverified_observation",
                        "cross_source_disagreement_policy": "preserve_as_separate_attributed_observation; do_not_merge_or_auto-resolve",
                    },
                })
                accepted += 1
                sample_results.append({"dataset_id": dataset_id, "row_index": row_index, "sample_id": sample_id, "status": "staged_for_adipe_review", "claim_status": "unverified_observation"})
            sample_results.append({"dataset_id": dataset_id, "status": "sample_inspected", "rows_requested": sample_rows_per_dataset, "rows_received": len(rows), "rows_staged": accepted, "rows_quarantined": quarantined})
        except DatasetDiscoveryError as exc:
            sample_results.append({"dataset_id": dataset_id, "status": "inspection_failed", "error": str(exc)})
        if request_pause_seconds: time.sleep(request_pause_seconds)
    out.mkdir(parents=True, exist_ok=True)
    discovery_path = out / "dataset-discovery.json"; manifest_path = out / "sample-manifest.json"
    adipe_report_path = out / "adipe-report.json"; review_pack_path = out / "aaia-review-pack.json"
    aaia_report_path = out / "aaia-assessment.json"
    discovery = {
        "schema_version": 1, "pipeline": "AURORA_BOUNDED_DATASET_DISCOVERY_V1",
        "created_at": datetime.now(timezone.utc).isoformat(), "discovery_source": "Hugging Face public dataset API",
        "dataset_count": len(dataset_records), "datasets": dataset_records, "sample_results": sample_results,
        "search_errors": search_errors, "limits": {"max_datasets": max_datasets, "sample_rows_per_dataset": sample_rows_per_dataset},
        "policy": {"full_dataset_downloaded": False, "only_bounded_viewer_samples_requested": True,
            "dataset_card_and_revision_recorded": True, "sample_text_persisted_only_for_pending_review": True,
            "possible_personal_data_patterns_quarantined": True, "heuristic_privacy_scan_is_not_comprehensive": True,
            "claims_are_unverified_and_source_attributed": True, "disagreements_are_not_auto_resolved": True,
            "training_approved": False, "training_started": False, "weights_changed": False},
    }
    discovery_path.write_text(json.dumps(discovery, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps({"records": sample_records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if sample_records:
        adipe = prepare_data_intelligence_batch(manifest_path, staging_root=staging, review_pack_path=review_pack_path, report_path=adipe_report_path)
        pack = json.loads(review_pack_path.read_text(encoding="utf-8"))
        aaia = build_learning_gate_report([{"candidate_id": x["candidate_id"], "kind": x["kind"], "evidence": x["evidence"]} for x in pack["candidates"]])
        aaia["note"] = "Automated pre-review only. Human rights, privacy, safety, quality, provenance and evaluation evidence remain pending."
        aaia_report_path.write_text(json.dumps(aaia, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        adipe = {"verified_unique_count": 0, "blocked_count": 0, "training_started": False}
        aaia = build_learning_gate_report([])
        adipe_report_path.write_text(json.dumps(adipe, indent=2) + "\n", encoding="utf-8")
        review_pack_path.write_text(json.dumps({"candidates": [], "approval_status": "not_approved"}, indent=2) + "\n", encoding="utf-8")
        aaia_report_path.write_text(json.dumps(aaia, indent=2) + "\n", encoding="utf-8")
    return {"status": "discovery_and_review_staging_complete", "datasets_discovered": len(dataset_records),
        "samples_staged": len(sample_records), "adipe_verified_unique": adipe.get("verified_unique_count", 0),
        "aaia_blocked": aaia.get("blocked_count", 0), "output_dir": str(out),
        "files": {"discovery": str(discovery_path), "sample_manifest": str(manifest_path),
            "adipe_report": str(adipe_report_path), "aaia_review_pack": str(review_pack_path),
            "aaia_assessment": str(aaia_report_path)},
        "training_approved": 0, "training_started": False, "weights_changed": False}
