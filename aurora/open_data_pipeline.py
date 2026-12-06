"""End-to-end bounded dataset discovery plus fail-closed open-data assessment.

This pipeline discovers tiny public samples for inspection, inventories metadata,
and produces an explicit rights/provenance report. It never approves training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aurora.dataset_discovery import discover_and_prepare_datasets
from aurora.open_data_policy import assess_open_data_record


class OpenDataPipelineError(ValueError):
    """Raised when catalogue or discovery inputs are malformed."""


def build_open_data_assessment(discovery: dict[str, Any], policy_catalog: dict[str, Any]) -> dict[str, Any]:
    """Assess each discovered dataset without treating a card licence as clearance."""
    if not isinstance(discovery, dict) or not isinstance(discovery.get("datasets"), list):
        raise OpenDataPipelineError("Discovery document must contain a datasets list.")
    resources = policy_catalog.get("resources") if isinstance(policy_catalog, dict) else None
    if not isinstance(resources, list):
        raise OpenDataPipelineError("Open-data policy catalogue must contain a resources list.")

    assessments = []
    for item in discovery["datasets"]:
        if not isinstance(item, dict):
            raise OpenDataPipelineError("Every discovered dataset must be an object.")
        dataset_id = item.get("dataset_id")
        source_url = item.get("dataset_url")
        revision = item.get("revision_or_version")
        # Do not infer a licence URL, upstream permission, privacy clearance or
        # item-level rights from a dataset-card string.
        evidence = {
            "source_id": f"huggingface:{dataset_id}" if isinstance(dataset_id, str) else "",
            "source_url": source_url if isinstance(source_url, str) else "",
            "version": revision if isinstance(revision, str) else "",
            "resource_type": "dataset",
            "license": item.get("license_claimed_by_card") or "unknown",
            "license_url": "",
            "intended_use": "foundation_pretraining",
            "upstream_terms_status": "pending",
            "content_rights_status": "unknown",
            "privacy_status": "pending",
            "provenance_status": "pending",
        }
        assessment = assess_open_data_record(evidence)
        assessment["dataset_id"] = dataset_id
        assessment["claimed_card_license"] = item.get("license_claimed_by_card")
        assessment["evidence_record"] = evidence
        assessments.append(assessment)

    return {
        "schema_version": 1,
        "pipeline": "AURORA_OPEN_DATA_DISCOVERY_AND_GATE_V1",
        "catalogue_resource_count": len(resources),
        "catalogue_resources": [
            {
                "id": item.get("id"),
                "resource_type": item.get("resource_type"),
                "license": item.get("license"),
                "status": item.get("status"),
                "url": item.get("url"),
            }
            for item in resources if isinstance(item, dict)
        ],
        "dataset_assessments": assessments,
        "summary": {
            "datasets_assessed": len(assessments),
            "blocked_pending_evidence": sum(x["status"] == "blocked_pending_evidence" for x in assessments),
            "evidence_complete_external_review_required": sum(
                x["status"] == "evidence_complete_external_rights_review_still_required" for x in assessments
            ),
            "training_eligible": 0,
            "legal_clearance_certified": 0,
            "training_started": False,
            "weights_changed": False,
        },
        "policy": {
            "catalogue_is_not_permission": True,
            "dataset_card_claim_is_not_item_level_rights_evidence": True,
            "unresolved_evidence_stays_blocked": True,
            "no_automatic_training": True,
        },
    }


def run_open_data_pipeline(
    discovery_catalog_path: str | Path,
    policy_catalog_path: str | Path,
    output_dir: str | Path,
    *,
    search_terms: list[str] | None = None,
    max_datasets: int = 3,
    sample_rows_per_dataset: int = 1,
) -> dict[str, Any]:
    """Run bounded discovery then write the combined assessment report."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        policy_catalog = json.loads(Path(policy_catalog_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OpenDataPipelineError(f"Cannot read open-data policy catalogue: {exc}") from exc
    if not isinstance(policy_catalog, dict) or not isinstance(policy_catalog.get("resources"), list):
        raise OpenDataPipelineError("Open-data policy catalogue must contain a resources list.")

    discovery_result = discover_and_prepare_datasets(
        discovery_catalog_path,
        output_dir=output / "discovery",
        search_terms=search_terms,
        max_datasets=max_datasets,
        sample_rows_per_dataset=sample_rows_per_dataset,
    )
    discovery_doc = json.loads((output / "discovery" / "dataset-discovery.json").read_text(encoding="utf-8"))
    report = build_open_data_assessment(discovery_doc, policy_catalog)
    report["discovery_result"] = discovery_result
    report_path = output / "open-data-pipeline-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"report": str(report_path), **report["summary"]}
