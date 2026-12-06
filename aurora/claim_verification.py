"""Evidence-led claim checking for AURORA's Knowledge River.

This engine organises attributed evidence and detects corroboration/conflict.
It does not browse, authenticate publishers, determine truth, or auto-approve
model training. Human/source verification remains a separate required step.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ClaimVerificationError(ValueError):
    """Raised for malformed claim/evidence records."""


_STANCES = {"supports", "refutes", "contextualises"}
_SOURCE_TYPES = {"primary", "secondary", "tertiary", "unknown"}


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ClaimVerificationError(f"{field} must be a non-empty string.")
    return value.strip()


def _validate_evidence(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ClaimVerificationError("Each evidence item must be an object.")
    source_id = _required_text(item.get("source_id"), "source_id")
    url = _required_text(item.get("url"), "url")
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ClaimVerificationError("Evidence URL must be HTTPS with a valid host and no embedded credentials.")
    digest = _required_text(item.get("content_sha256"), "content_sha256").lower()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ClaimVerificationError("content_sha256 must be a 64-character SHA-256 hex digest.")
    stance = _required_text(item.get("stance"), "stance").lower()
    if stance not in _STANCES:
        raise ClaimVerificationError(f"stance must be one of {sorted(_STANCES)}.")
    source_type = str(item.get("source_type", "unknown")).lower()
    if source_type not in _SOURCE_TYPES:
        raise ClaimVerificationError(f"source_type must be one of {sorted(_SOURCE_TYPES)}.")
    excerpt = _required_text(item.get("excerpt"), "excerpt")
    if len(excerpt) > 1200:
        raise ClaimVerificationError("Evidence excerpt exceeds 1200 characters.")
    host = parsed.hostname.lower()
    publisher = str(item.get("publisher", "")).strip()
    # Independence is derived from the URL host, never from caller-supplied labels.
    # Strip only the common www prefix; do not attempt an unreliable public-suffix guess.
    host_group = host.removeprefix("www.")
    supplied_group = str(item.get("independence_group", "")).strip()
    return {
        "source_id": source_id,
        "url": url,
        "host": host,
        "publisher": publisher,
        "source_type": source_type,
        "content_sha256": digest,
        "stance": stance,
        "excerpt": excerpt,
        "independence_group": host_group,
        "supplied_independence_group_untrusted": supplied_group or None,
        "independence_group_basis": "normalized_url_hostname",
        "checked_at": str(item.get("checked_at", "")).strip(),
        "source_authentication": "not_independently_verified",
        "source_metadata": "self_reported_unless_human_checked",
    }


def assess_claim(record: dict[str, Any], *, minimum_independent_sources: int = 2) -> dict[str, Any]:
    """Create a cautious evidence map for one atomic claim."""
    if not isinstance(record, dict):
        raise ClaimVerificationError("Claim record must be an object.")
    claim_id = _required_text(record.get("claim_id"), "claim_id")
    claim_text = _required_text(record.get("claim"), "claim")
    if len(claim_text) > 2000:
        raise ClaimVerificationError("Claim exceeds 2000 characters.")
    evidence = record.get("evidence", [])
    if not isinstance(evidence, list):
        raise ClaimVerificationError("evidence must be a list.")
    if isinstance(minimum_independent_sources, bool) or not isinstance(minimum_independent_sources, int) or minimum_independent_sources < 2:
        raise ClaimVerificationError("minimum_independent_sources must be an integer of at least 2.")
    rows = [_validate_evidence(item) for item in evidence]
    ids = [item["source_id"] for item in rows]
    if len(ids) != len(set(ids)):
        raise ClaimVerificationError("Duplicate source_id in one claim evidence list.")

    stances = {item["stance"] for item in rows}
    independent_groups = {item["independence_group"] for item in rows}
    direct = [item for item in rows if item["stance"] in {"supports", "refutes"}]
    direct_groups = {item["independence_group"] for item in direct}
    # Exact duplicate excerpts/content hashes are not independent corroboration,
    # even when copied onto different hostnames. Use the conservative lower bound.
    direct_hashes = {item["content_sha256"] for item in direct}
    effective_direct_groups = min(len(direct_groups), len(direct_hashes))
    primary = [item for item in direct if item["source_type"] == "primary"]
    primary_groups = {item["independence_group"] for item in primary}
    effective_primary_groups = min(len(primary_groups), len({item["content_sha256"] for item in primary}))
    support_rows = [item for item in rows if item["stance"] == "supports"]
    refute_rows = [item for item in rows if item["stance"] == "refutes"]
    support_groups = {item["independence_group"] for item in support_rows}
    refute_groups = {item["independence_group"] for item in refute_rows}
    effective_support_groups = min(len(support_groups), len({item["content_sha256"] for item in support_rows}))
    effective_refute_groups = min(len(refute_groups), len({item["content_sha256"] for item in refute_rows}))

    if support_groups and refute_groups:
        status = "contested"
    elif effective_direct_groups >= minimum_independent_sources and effective_primary_groups >= 1:
        status = "corroborated_support" if support_groups else "corroborated_refutation"
    elif direct:
        status = "provisional_support" if support_groups else "provisional_refutation"
    else:
        status = "insufficient_evidence"

    # Automated evidence routing: buckets describe evidence strength, not absolute truth.
    if status == "contested":
        knowledge_bucket = "disputed_information"
        confidence_band = "conflicting"
    elif status == "corroborated_refutation":
        knowledge_bucket = "bad_information_candidate"
        confidence_band = "strong_evidence_against"
    elif status == "corroborated_support":
        knowledge_bucket = "supported_information_candidate"
        confidence_band = "strong_evidence_for"
    elif status == "provisional_refutation":
        knowledge_bucket = "suspicious_unverified_information"
        confidence_band = "weak_evidence_against"
    elif status == "provisional_support":
        knowledge_bucket = "weakly_supported_information"
        confidence_band = "weak_evidence_for"
    else:
        knowledge_bucket = "unverified_information"
        confidence_band = "insufficient"

    return {
        "claim_id": claim_id,
        "claim": claim_text,
        "evidence_count": len(rows),
        "independent_source_groups": len(independent_groups),
        "direct_independent_source_groups": effective_direct_groups,
        "hostname_direct_source_groups": len(direct_groups),
        "unique_direct_evidence_hashes": len(direct_hashes),
        "primary_source_groups": effective_primary_groups,
        "hostname_primary_source_groups": len(primary_groups),
        "supporting_independent_source_groups": effective_support_groups,
        "refuting_independent_source_groups": effective_refute_groups,
        "supporting_source_groups": sorted(support_groups),
        "refuting_source_groups": sorted(refute_groups),
        "contextualising_source_groups": sorted(
            {item["independence_group"] for item in rows if item["stance"] == "contextualises"}
        ),
        "status": status,
        "knowledge_bucket": knowledge_bucket,
        "confidence_band": confidence_band,
        "truth_status": "not_established",
        "assessment_mode": "automated_evidence_comparison",
        "human_review_required": False,
        "training_eligibility": "not_granted",
        "evidence": rows,
        "limitations": [
            "Corroboration is a signal, not proof that a claim is true.",
            "Independence groups are derived from URL hostnames; supplied grouping labels are retained only as untrusted metadata.",
            "Exact duplicate evidence hashes are not counted as independent corroboration across different hostnames.",
            "Distinct hashes do not prove distinct authorship; paraphrased syndication and common ownership may still exist across domains.",
            "Hostname grouping is conservative but cannot detect common ownership across different domains or prove publisher independence.",
            "Source types are supplied metadata and are not independently authenticated.",
            "Evidence excerpts and URLs are supplied records; this engine does not fetch or authenticate their contents.",
            "Claims may be time-sensitive, context-dependent, ambiguous, or outside the evidence scope.",
            "AI-provider agreement is not counted as independent evidence.",
        ],
    }


def build_claim_verification_report(
    records: list[dict[str, Any]], *, minimum_independent_sources: int = 2
) -> dict[str, Any]:
    """Build an evidence map while preserving contradictory sources."""
    if not isinstance(records, list):
        raise ClaimVerificationError("records must be a list.")
    claims = [
        assess_claim(item, minimum_independent_sources=minimum_independent_sources)
        for item in records
    ]
    ids = [item["claim_id"] for item in claims]
    if len(ids) != len(set(ids)):
        raise ClaimVerificationError("claim_id values must be unique in one report.")
    canonical = json.dumps(claims, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {
        "schema_version": 1,
        "engine": "AURORA_EVIDENCE_LEDGER_V1",
        "claim_count": len(claims),
        "status_counts": {
            status: sum(item["status"] == status for item in claims)
            for status in sorted({item["status"] for item in claims})
        },
        "all_claims_truth_not_established": all(item["truth_status"] == "not_established" for item in claims),
        "knowledge_bucket_counts": {
            bucket: sum(item["knowledge_bucket"] == bucket for item in claims)
            for bucket in sorted({item["knowledge_bucket"] for item in claims})
        },
        "human_review_required": False,
        "training_eligibility": "not_granted",
        "report_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "claims": claims,
        "policy": "Automated evidence comparison routes claims into evidence-strength buckets without claiming certainty. Strong refutation is a bad-information candidate, not an infallible truth verdict. No human review is required in the normal pipeline; training eligibility remains a separate rights, privacy, safety and evaluation gate.",
    }


def read_claim_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSON file containing a claims array."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClaimVerificationError(f"Cannot read claim input: {exc}") from exc
    records = payload.get("claims") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ClaimVerificationError("Input JSON must contain a claims array.")
    return records


def write_claim_report(path: str | Path, report: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
