"""Fail-closed assessment of open-data evidence for AURORA.

This module separates software licences, dataset/database licences, and rights in
underlying works. It deliberately cannot certify copyright or grant training rights.
"""
from __future__ import annotations

from typing import Any

SOFTWARE_LICENSES = {"MIT", "APACHE-2.0", "BSD-2-CLAUSE", "BSD-3-CLAUSE"}
DATASET_LICENSES = {"ODC-BY-1.0", "CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}
CONTENT_RIGHTS = {
    "contributor_owned_permission",
    "public_domain_verified_for_jurisdiction",
    "explicit_per_item_training_license",
}
REQUIRED = (
    "source_id", "source_url", "version", "resource_type", "license",
    "license_url", "intended_use", "upstream_terms_status",
    "content_rights_status", "privacy_status", "provenance_status",
)


def assess_open_data_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return an evidence assessment; never turn metadata into legal clearance."""
    missing = [key for key in REQUIRED if not str(record.get(key, "")).strip()]
    resource_type = str(record.get("resource_type", "")).strip().lower()
    license_id = str(record.get("license", "")).strip().upper()
    warnings: list[str] = []

    if resource_type not in {"software", "dataset", "content_collection", "model", "benchmark"}:
        warnings.append("unknown_resource_type")
    if resource_type == "software" and license_id not in SOFTWARE_LICENSES:
        warnings.append("software_license_not_in_recognized_allowlist")
    if resource_type in {"dataset", "content_collection"} and license_id not in DATASET_LICENSES:
        warnings.append("dataset_license_not_in_recognized_allowlist")
    if resource_type == "software":
        warnings.append("software_license_does_not_license_training_examples_or_model_outputs")
    if resource_type in {"dataset", "content_collection"}:
        warnings.append("dataset_or_database_license_may_not_cover_underlying_works")
    if record.get("upstream_terms_status") != "checked_and_compatible":
        warnings.append("upstream_terms_not_cleared")
    if record.get("content_rights_status") not in CONTENT_RIGHTS:
        warnings.append("underlying_content_training_rights_not_established")
    if record.get("privacy_status") != "screened_no_unresolved_personal_data":
        warnings.append("privacy_review_incomplete")
    if record.get("provenance_status") != "complete_and_version_pinned":
        warnings.append("provenance_incomplete_or_unpinned")
    if str(record.get("intended_use", "")).strip().lower() not in {
        "foundation_pretraining", "supervised_finetuning", "evaluation_only",
        "retrieval_only", "research_only",
    }:
        warnings.append("intended_use_not_recognized")

    # Structural caveats (e.g. a database licence may not cover underlying works)
    # remain visible but do not make a metadata-completeness check impossible.
    blocking_warnings = [warning for warning in warnings if warning not in {
        "software_license_does_not_license_training_examples_or_model_outputs",
        "dataset_or_database_license_may_not_cover_underlying_works",
    }]
    evidence_complete = not missing and not blocking_warnings
    return {
        "source_id": record.get("source_id"),
        "status": "evidence_complete_external_rights_review_still_required" if evidence_complete
                  else "blocked_pending_evidence",
        "missing_fields": missing,
        "warnings": warnings,
        "training_eligibility_granted": False,
        "legal_clearance_certified": False,
        "note": (
            "This is a mechanical completeness check, not legal advice or proof of permission. "
            "An open-source software licence does not license arbitrary training data. "
            "A dataset/database licence may not cover copyrights, privacy, contracts, or terms "
            "applicable to the underlying works. No model training is authorised by this report."
        ),
    }
