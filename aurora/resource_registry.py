"""Validate the research resource catalogue and build a conservative local registry.

This module records discovery metadata. It never downloads datasets, grants rights,
approves training, or starts a training run.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ResourceRegistryError(ValueError):
    """Raised when a resource catalogue is malformed or unsafe to index."""


COLLECTIONS = (
    "datasets_and_archives",
    "frameworks_and_reference_implementations",
    "compute_options",
    "training_references",
)


def _valid_https_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc) and not parsed.username and not parsed.password


def validate_resource_catalog(catalog: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 1:
        raise ResourceRegistryError("catalogue must be an object with schema_version 1")
    if not isinstance(catalog.get("title"), str) or not catalog["title"].strip():
        raise ResourceRegistryError("catalogue title is required")
    seen: set[str] = set()
    counts: dict[str, int] = {}
    for collection in COLLECTIONS:
        entries = catalog.get(collection)
        if not isinstance(entries, list):
            raise ResourceRegistryError(f"{collection} must be an array")
        counts[collection] = len(entries)
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ResourceRegistryError(f"{collection}[{index}] must be an object")
            resource_id = entry.get("id")
            if not isinstance(resource_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", resource_id):
                raise ResourceRegistryError(f"{collection}[{index}] has an invalid id")
            if resource_id in seen:
                raise ResourceRegistryError(f"duplicate resource id: {resource_id}")
            seen.add(resource_id)
            if not isinstance(entry.get("name"), str) or not entry["name"].strip():
                raise ResourceRegistryError(f"{resource_id}: name is required")
            if not _valid_https_url(entry.get("url")):
                raise ResourceRegistryError(f"{resource_id}: url must be a credential-free HTTPS URL")
            for key in ("source_code", "library", "api", "docs", "faq", "tutorials", "notebooks", "index_tools"):
                if key in entry and not _valid_https_url(entry[key]):
                    raise ResourceRegistryError(f"{resource_id}: {key} must be a credential-free HTTPS URL")
            if "modalities" in entry and (
                not isinstance(entry["modalities"], list)
                or not all(isinstance(item, str) and item.strip() for item in entry["modalities"])
            ):
                raise ResourceRegistryError(f"{resource_id}: modalities must be an array of non-empty strings")
    return {"valid": True, "resource_count": len(seen), "collection_counts": counts}


def _classify(collection: str, entry: dict[str, Any]) -> str:
    if collection == "datasets_and_archives":
        if entry["id"] in {"common_crawl", "arxiv"}:
            return "exposure_only"
        return "review_required"
    if collection == "compute_options":
        return "approval_required" if str(entry.get("cost_class", "")).startswith("paid") else "reference_only"
    return "reference_only"


def build_resource_registry(catalog_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    source = Path(catalog_path)
    destination = Path(output_path)
    raw = source.read_bytes()
    try:
        catalog = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResourceRegistryError(f"cannot parse catalogue: {exc}") from exc
    validation = validate_resource_catalog(catalog)
    resources = []
    for collection in COLLECTIONS:
        for entry in catalog[collection]:
            resources.append({
                "id": entry["id"],
                "name": entry["name"],
                "collection": collection,
                "url": entry["url"],
                "modalities": entry.get("modalities", []),
                "purpose": entry.get("purpose", entry.get("role", "")),
                "licence_note": entry.get("licence_note", "Not specified in catalogue; investigate before use."),
                "verification": entry.get("verification", "not_recorded"),
                "recommendation": entry.get("recommendation", "not_recorded"),
                "status": _classify(collection, entry),
                "training_approved": False,
                "rights_review": "pending",
                "privacy_review": "pending",
                "quality_review": "pending",
                "provenance_review": "pending",
                "catalogue_constraints": entry.get("constraints", []),
            })
    report = {
        "schema_version": 1,
        "registry_type": "discovery_metadata_only",
        "catalogue_path": source.as_posix(),
        "catalogue_sha256": hashlib.sha256(raw).hexdigest(),
        "resource_count": len(resources),
        "validation": validation,
        "policy": {
            "catalogue_verification_is_not_item_level_verification": True,
            "public_access_is_not_training_permission": True,
            "licence_label_is_not_legal_clearance": True,
            "no_dataset_downloaded": True,
            "no_training_approval_granted": True,
            "training_started": False,
        },
        "resources": resources,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
