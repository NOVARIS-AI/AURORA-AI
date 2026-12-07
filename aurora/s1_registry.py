"""Validation helpers for the user-supplied AURORA S1 source registry.

The registry is a discovery catalogue, never a rights approval or training manifest.
"""
from __future__ import annotations

from collections import Counter
from typing import Any
from urllib.parse import urlparse


class S1RegistryError(ValueError):
    """Raised when the S1 source registry is malformed or overclaims approval."""


def _is_http_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_s1_registry(registry: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(registry, dict) or registry.get("schema_version") != 1:
        raise S1RegistryError("Unsupported S1 registry schema.")
    if registry.get("status") != "catalogue_only":
        raise S1RegistryError("S1 registry must remain catalogue_only.")
    policy = registry.get("policy")
    if not isinstance(policy, dict) or policy.get("training_authorized") is not False:
        raise S1RegistryError("A discovery registry cannot authorize training.")

    lanes = registry.get("capability_lanes")
    candidates = registry.get("user_master_directory")
    references = registry.get("previous_user_supplied_sources")
    if not isinstance(lanes, list) or not lanes:
        raise S1RegistryError("capability_lanes must be a non-empty list.")
    if not isinstance(candidates, list) or not candidates:
        raise S1RegistryError("user_master_directory must be a non-empty list.")
    if not isinstance(references, list):
        raise S1RegistryError("previous_user_supplied_sources must be a list.")

    lane_ids = [item.get("id") for item in lanes if isinstance(item, dict)]
    if len(lane_ids) != len(lanes) or len(set(lane_ids)) != len(lane_ids):
        raise S1RegistryError("Capability lane IDs must be present and unique.")
    candidate_ids: set[str] = set()
    lane_counts: Counter[str] = Counter()
    for item in candidates:
        if not isinstance(item, dict):
            raise S1RegistryError("Every candidate must be an object.")
        candidate_id = item.get("id")
        if not isinstance(candidate_id, str) or not candidate_id or candidate_id in candidate_ids:
            raise S1RegistryError("Candidate IDs must be present and unique.")
        candidate_ids.add(candidate_id)
        lane = item.get("lane")
        if lane not in lane_ids:
            raise S1RegistryError(f"Candidate {candidate_id} refers to an unknown lane.")
        lane_counts[lane] += 1
        if not isinstance(item.get("source_identifier"), str) or not item["source_identifier"].strip():
            raise S1RegistryError(f"Candidate {candidate_id} is missing its source identifier.")
        if not _is_http_url(item.get("source_url")):
            raise S1RegistryError(f"Candidate {candidate_id} has an invalid source URL.")
        if item.get("supplied_by") != "user_master_directory_2026-12-07":
            raise S1RegistryError(f"Candidate {candidate_id} lost its user-supplied provenance.")
        if item.get("review_status") != "pending" or item.get("training_eligible") is not False:
            raise S1RegistryError(f"Candidate {candidate_id} cannot be pre-approved.")

    reference_ids: set[str] = set()
    for item in references:
        if not isinstance(item, dict):
            raise S1RegistryError("Every previous source reference must be an object.")
        ref_id = item.get("id")
        if not isinstance(ref_id, str) or not ref_id or ref_id in reference_ids:
            raise S1RegistryError("Previous source reference IDs must be unique.")
        reference_ids.add(ref_id)
        if not _is_http_url(item.get("url")):
            raise S1RegistryError(f"Previous source {ref_id} has an invalid URL.")
        if item.get("supplied_by") != "user_previous_source_list":
            raise S1RegistryError(f"Previous source {ref_id} lost its provenance.")
        if item.get("training_eligible") is not False:
            raise S1RegistryError(f"Previous source {ref_id} cannot be pre-approved.")

    return {
        "schema_version": 1,
        "status": "catalogue_only",
        "training_authorized": False,
        "capability_lane_count": len(lanes),
        "master_directory_candidate_count": len(candidates),
        "previous_user_source_count": len(references),
        "existing_staged_source_count": len(registry.get("existing_staged_corpus_sources", [])),
        "candidate_counts_by_lane": dict(sorted(lane_counts.items())),
        "all_candidates_pending_review": True,
    }
