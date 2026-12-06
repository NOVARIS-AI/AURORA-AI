"""Join bounded dataset discovery to fail-closed open-data evidence checks.

Dataset-card metadata is treated as a claim, never as permission. Missing rights,
privacy, upstream-terms or provenance evidence remains blocked. This bridge never
grants training eligibility or starts training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aurora.open_data_policy import assess_open_data_record

EVIDENCE_FIELDS = (
    "license", "license_url", "intended_use", "upstream_terms_status",
    "content_rights_status", "privacy_status", "provenance_status",
)


class DiscoveryRightsBridgeError(ValueError):
    """Raised for malformed discovery or evidence input."""


def _read_json(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiscoveryRightsBridgeError(f"Cannot read JSON input {path}: {exc}") from exc


def build_discovery_rights_report(
    discovery_path: str | Path,
    *,
    output_path: str | Path,
    evidence_path: str | Path | None = None,
) -> dict[str, Any]:
    """Assess each discovered dataset without treating a card licence as clearance."""
    discovery = _read_json(discovery_path)
    if not isinstance(discovery, dict) or not isinstance(discovery.get("datasets"), list):
        raise DiscoveryRightsBridgeError("Discovery input must contain a datasets array.")

    supplied: dict[str, dict[str, Any]] = {}
    if evidence_path:
        payload = _read_json(evidence_path)
        records = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(records, dict):
            raise DiscoveryRightsBridgeError("Evidence file must contain a records object keyed by dataset_id.")
        for dataset_id, record in records.items():
            if not isinstance(dataset_id, str) or not isinstance(record, dict):
                raise DiscoveryRightsBridgeError("Evidence records must map dataset IDs to JSON objects.")
            unknown = sorted(set(record) - set(EVIDENCE_FIELDS))
            if unknown:
                raise DiscoveryRightsBridgeError(
                    f"Evidence for {dataset_id} contains unsupported fields: {', '.join(unknown)}"
                )
            supplied[dataset_id] = record

    assessments = []
    seen: set[str] = set()
    for dataset in discovery["datasets"]:
        if not isinstance(dataset, dict) or not isinstance(dataset.get("dataset_id"), str):
            raise DiscoveryRightsBridgeError("Every discovered dataset needs a dataset_id.")
        dataset_id = dataset["dataset_id"]
        if dataset_id in seen:
            raise DiscoveryRightsBridgeError(f"Duplicate dataset_id in discovery input: {dataset_id}")
        seen.add(dataset_id)
        revision = str(dataset.get("revision_or_version") or "version_not_pinned")
        card_license = dataset.get("license_claimed_by_card")
        evidence = supplied.get(dataset_id, {})
        record = {
            "source_id": f"huggingface:{dataset_id}@{revision}",
            "source_url": dataset.get("dataset_url") or f"https://huggingface.co/datasets/{dataset_id}",
            "version": revision,
            "resource_type": "dataset",
            # The card's declared licence is merely a starting claim. An explicit
            # evidence record must still identify and substantiate the exact terms.
            "license": evidence.get("license") or (card_license if isinstance(card_license, str) else "unknown"),
            "license_url": evidence.get("license_url") or "",
            "intended_use": evidence.get("intended_use") or "foundation_pretraining",
            "upstream_terms_status": evidence.get("upstream_terms_status") or "pending",
            "content_rights_status": evidence.get("content_rights_status") or "unknown",
            "privacy_status": evidence.get("privacy_status") or "pending",
            "provenance_status": evidence.get("provenance_status") or "incomplete",
        }
        assessment = assess_open_data_record(record)
        assessments.append({
            "dataset_id": dataset_id,
            "dataset_url": record["source_url"],
            "revision_or_version": revision,
            "license_claimed_by_card": card_license,
            "evidence_record": record,
            "assessment": assessment,
            "training_eligibility_granted": False,
        })

    status_counts: dict[str, int] = {}
    for item in assessments:
        status = item["assessment"]["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_DISCOVERY_TO_OPEN_DATA_EVIDENCE_V1",
        "dataset_count": len(assessments),
        "status_counts": status_counts,
        "assessments": assessments,
        "policy": {
            "dataset_card_license_is_unverified_claim": True,
            "missing_evidence_fails_closed": True,
            "automated_report_is_not_legal_clearance": True,
            "training_eligibility_granted": False,
            "training_started": False,
            "weights_changed": False,
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
