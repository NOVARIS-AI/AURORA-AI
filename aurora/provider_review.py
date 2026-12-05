"""Provider-assisted claim review with explicit uncertainty.

This module compares structured assessments returned by external AI providers.
It does not call providers, verify facts, or treat model agreement as proof.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_ALLOWED_VERDICTS = {"supports", "refutes", "mixed", "insufficient"}
_ALLOWED_SOURCE_TYPES = {"primary", "secondary", "tertiary", "unknown"}


class ProviderReviewError(ValueError):
    """Raised when provider assessments are malformed or unsafe to compare."""


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProviderReviewError(f"{field} must be a non-empty string.")
    return value.strip()


def validate_assessment(record: dict[str, Any]) -> dict[str, Any]:
    """Validate one provider assessment and normalise its evidence metadata."""
    if not isinstance(record, dict):
        raise ProviderReviewError("Each assessment must be a JSON object.")
    claim_id = _nonempty(record.get("claim_id"), "claim_id")
    provider = _nonempty(record.get("provider"), "provider")
    verdict = _nonempty(record.get("verdict"), "verdict").lower()
    if verdict not in _ALLOWED_VERDICTS:
        raise ProviderReviewError(f"Unsupported verdict {verdict!r}.")
    rationale = _nonempty(record.get("rationale"), "rationale")
    evidence = record.get("evidence", [])
    if not isinstance(evidence, list):
        raise ProviderReviewError("evidence must be a list.")
    normalised_evidence = []
    for item in evidence:
        if not isinstance(item, dict):
            raise ProviderReviewError("Each evidence item must be an object.")
        source_id = _nonempty(item.get("source_id"), "evidence.source_id")
        source_type = str(item.get("source_type", "unknown")).lower()
        if source_type not in _ALLOWED_SOURCE_TYPES:
            raise ProviderReviewError(f"Unsupported source_type {source_type!r}.")
        url = item.get("url")
        if url is not None:
            url = _nonempty(url, "evidence.url")
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ProviderReviewError("Evidence URLs must be absolute HTTP(S) URLs.")
        normalised_evidence.append({
            "source_id": source_id,
            "title": str(item.get("title", "")).strip(),
            "publisher": str(item.get("publisher", "")).strip(),
            "published_at": str(item.get("published_at", "")).strip(),
            "source_type": source_type,
            "url": url,
            "supports_claim": item.get("supports_claim"),
        })
    return {
        "schema_version": 1,
        "claim_id": claim_id,
        "provider": provider,
        "verdict": verdict,
        "rationale": rationale,
        "evidence": normalised_evidence,
        "provider_model": str(record.get("provider_model", "")).strip(),
        "reviewed_at": str(record.get("reviewed_at", "")).strip(),
        "review_status": "provider_assessment_unverified",
    }


def aggregate_assessments(
    assessments: list[dict[str, Any]], *, minimum_providers: int = 2
) -> dict[str, Any]:
    """Summarise provider disagreement without converting votes into truth."""
    if minimum_providers < 1:
        raise ProviderReviewError("minimum_providers must be at least 1.")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for raw in assessments:
        item = validate_assessment(raw)
        identity = (item["claim_id"], item["provider"].casefold())
        if identity in seen:
            raise ProviderReviewError(
                f"Duplicate assessment for claim {identity[0]!r} from provider {identity[1]!r}."
            )
        seen.add(identity)
        grouped[item["claim_id"]].append(item)

    results = []
    for claim_id in sorted(grouped):
        rows = grouped[claim_id]
        verdicts = {row["verdict"] for row in rows}
        providers = sorted({row["provider"] for row in rows})
        evidence_ids = sorted({
            evidence["source_id"]
            for row in rows
            for evidence in row["evidence"]
        })
        if len(providers) < minimum_providers:
            status = "insufficient_provider_reviews"
        elif len(verdicts) > 1:
            status = "provider_disagreement"
        elif verdicts == {"supports"}:
            status = "provisional_provider_support"
        elif verdicts == {"refutes"}:
            status = "provisional_provider_refutation"
        elif verdicts == {"mixed"}:
            status = "mixed_provider_assessments"
        else:
            status = "insufficient_evidence_reported"

        results.append({
            "claim_id": claim_id,
            "status": status,
            "provider_count": len(providers),
            "providers": providers,
            "verdict_counts": {
                verdict: sum(row["verdict"] == verdict for row in rows)
                for verdict in sorted(_ALLOWED_VERDICTS)
                if any(row["verdict"] == verdict for row in rows)
            },
            "evidence_source_ids": evidence_ids,
            "assessments": rows,
            "truth_status": "unverified",
            "training_eligibility": "not_granted",
            "independence_status": "not_established",
            "limitations": [
                "Provider agreement is not proof of truth.",
                "Providers may share training data, sources, or failure modes.",
                "Evidence source IDs do not establish publisher independence.",
                "Evidence content and source authority require separate checking.",
            ],
        })
    return {
        "schema_version": 1,
        "engine": "aurora-provider-review",
        "review_policy": "multi-provider comparison; no automated truth promotion",
        "summary": {
            "claim_count": len(results),
            "assessment_count": sum(len(rows) for rows in grouped.values()),
            "all_claims_unverified": True,
        },
        "claims": results,
    }


def read_assessments(path: str | Path) -> list[dict[str, Any]]:
    """Read one JSON assessment per non-empty JSONL line."""
    source = Path(path)
    records = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProviderReviewError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ProviderReviewError(f"Line {line_number} must contain a JSON object.")
        records.append(value)
    return records


def write_review(path: str | Path, result: dict[str, Any]) -> None:
    """Write a deterministic, readable review report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
