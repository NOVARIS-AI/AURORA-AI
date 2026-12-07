"""Create a source review ledger from staged rows and the full S1 catalogue.

The ledger is an administrative checklist only. It never authorizes training
or substitutes for exact-sample rights receipts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _pending_catalogue_item(item: dict[str, Any], collection: str) -> dict[str, Any]:
    identifier = item.get("source_identifier") or item.get("id") or item.get("url")
    return {
        "catalogue_id": item.get("id"),
        "source_id": f"catalogue:{collection}:{identifier}",
        "name": item.get("name"),
        "source_identifier": identifier,
        "source_url": item.get("source_url") or item.get("url"),
        "source_kind": item.get("source_kind", "reference"),
        "lane": item.get("lane"),
        "modalities": item.get("modalities", []),
        "supplied_by": item.get("supplied_by"),
        "collection_group": item.get("collection_group", collection),
        "declared_license_claim": item.get("license_status", "unverified"),
        "access_status": item.get("access_status", "unverified"),
        "payload_status": item.get("payload_status", "unverified"),
        "sample_count": 0,
        "sample_ids": [],
        "review_status": "pending",
        "review_fields": {
            "exact_release_or_revision": None,
            "license_or_permission_evidence_url": None,
            "license_scope_and_restrictions": None,
            "data_subject_privacy_review": None,
            "quality_and_duplicate_review": None,
            "benchmark_contamination_review": None,
            "reviewer": None,
            "reviewed_at": None,
            "decision_rationale": None,
        },
        "training_eligible": False,
        "warning": "Discovery catalogue entry only; verify exact release, rights, privacy, quality and payload before staging or training.",
    }


def create_source_review_ledger(
    manifest_path: str | Path,
    output_path: str | Path,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported staged corpus manifest.")
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Manifest records must be a list.")

    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        context = record.get("source_context")
        if not isinstance(context, dict):
            context = {}
        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            continue
        item = grouped.setdefault(source_id, {
            "source_id": source_id,
            "dataset_id": context.get("dataset_id"),
            "dataset_url": context.get("dataset_url"),
            "revision": context.get("revision"),
            "split": context.get("split"),
            "declared_license_claim": context.get("license_claim"),
            "source_kind": "staged_dataset",
            "sample_count": 0,
            "sample_ids": [],
            "review_status": "pending",
            "review_fields": {
                "exact_release_or_revision": None,
                "license_or_permission_evidence_url": None,
                "license_scope_and_restrictions": None,
                "data_subject_privacy_review": None,
                "quality_and_duplicate_review": None,
                "benchmark_contamination_review": None,
                "reviewer": None,
                "reviewed_at": None,
                "decision_rationale": None,
            },
            "training_eligible": False,
            "warning": "Do not mark approved based only on public availability or this generated ledger.",
        })
        item["sample_count"] += 1
        sample_id = record.get("sample_id")
        if isinstance(sample_id, str):
            item["sample_ids"].append(sample_id)

    catalogue_sources: list[dict[str, Any]] = []
    if registry_path is not None:
        registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
        if not isinstance(registry, dict) or registry.get("schema_version") != 1:
            raise ValueError("Unsupported S1 source registry.")
        collections = (
            ("new_master_directory", registry.get("user_master_directory", [])),
            ("previous_user_supplied_sources", registry.get("previous_user_supplied_sources", [])),
            ("existing_staged_corpus_sources", registry.get("existing_staged_corpus_sources", [])),
        )
        for collection, entries in collections:
            if not isinstance(entries, list):
                raise ValueError(f"Registry collection {collection} must be a list.")
            for entry in entries:
                if isinstance(entry, dict):
                    catalogue_sources.append(_pending_catalogue_item(entry, collection))

    sources = sorted(grouped.values(), key=lambda x: x["source_id"])
    catalogue_sources.sort(key=lambda x: x["source_id"])
    ledger = {
        "schema_version": 2,
        "purpose": "aurora_source_rights_privacy_quality_review",
        "status": "review_pending",
        "training_authorized": False,
        "staged_source_count": len(sources),
        "catalogue_source_count": len(catalogue_sources),
        "source_count": len(sources) + len(catalogue_sources),
        "sample_count": sum(x["sample_count"] for x in sources),
        "sources": sources,
        "catalogue_sources": catalogue_sources,
        "note": "Catalogue entries are discovery references, not staged payloads. Source-level review does not replace exact-sample rights receipts or per-sample approvals.",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return ledger
