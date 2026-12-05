"""Evidence-linking review for Knowledge River candidate claims.

This is an auditable retrieval heuristic, not an automated truth detector.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[\w'-]+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "to", "was", "we", "were", "what", "when", "which",
    "who", "will", "with", "you", "your",
}
_NEGATION = {"not", "no", "never", "neither", "without", "cannot", "can't", "isn't", "doesn't"}


class EvidenceReviewError(ValueError):
    """Raised when an input Knowledge River bundle is malformed."""


def _terms(text: str) -> set[str]:
    return {
        token.lower() for token in _WORD_RE.findall(text)
        if len(token) > 2 and token.lower() not in _STOPWORDS
    }


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def review_knowledge_bundle(
    bundle_path: str | Path,
    output_path: str | Path,
    *,
    minimum_overlap: float = 0.25,
    maximum_evidence_per_claim: int = 8,
) -> dict[str, Any]:
    """Attach lexical evidence candidates to claims while preserving uncertainty."""
    if not 0.0 < minimum_overlap <= 1.0:
        raise EvidenceReviewError("minimum_overlap must be greater than 0 and at most 1.")
    if maximum_evidence_per_claim < 1:
        raise EvidenceReviewError("maximum_evidence_per_claim must be at least 1.")

    try:
        bundle = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceReviewError(f"Cannot read Knowledge River bundle: {exc}") from exc

    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
        raise EvidenceReviewError("Unsupported or malformed Knowledge River bundle.")
    claims = bundle.get("candidate_claims")
    segments = bundle.get("segments")
    sources = bundle.get("sources")
    if not isinstance(claims, list) or not isinstance(segments, list) or not isinstance(sources, list):
        raise EvidenceReviewError("Bundle must contain candidate_claims, segments, and sources lists.")

    source_by_id = {
        item.get("source_id"): item for item in sources
        if isinstance(item, dict) and isinstance(item.get("source_id"), str)
    }
    prepared_segments = []
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            raise EvidenceReviewError("Every segment must be an object with text.")
        source_id = segment.get("source_id")
        if source_id not in source_by_id:
            raise EvidenceReviewError(f"Segment references unknown source {source_id!r}.")
        prepared_segments.append((segment, _terms(segment["text"])))

    reviewed_claims = []
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
            raise EvidenceReviewError("Every candidate claim must be an object with text.")
        claim_terms = _terms(claim["text"])
        if not claim_terms:
            reviewed_claims.append({
                "claim_id": claim.get("claim_id"),
                "text": claim["text"],
                "original_source_id": claim.get("source_id"),
                "original_segment_id": claim.get("segment_id"),
                "evidence_candidates": [],
                "review_status": "insufficient_terms",
                "verification_status": "unverified",
            })
            continue

        candidates = []
        for segment, segment_terms in prepared_segments:
            if segment.get("segment_id") == claim.get("segment_id"):
                continue
            intersection = claim_terms & segment_terms
            if not intersection:
                continue
            score = len(intersection) / len(claim_terms)
            if score < minimum_overlap:
                continue
            source = source_by_id[segment["source_id"]]
            claim_negated = bool(claim_terms & _NEGATION)
            evidence_negated = bool(segment_terms & _NEGATION)
            if claim_negated != evidence_negated:
                relation = "possible_conflict_signal"
            else:
                relation = "possible_topical_support"
            candidates.append({
                "segment_id": segment.get("segment_id"),
                "source_id": segment.get("source_id"),
                "dataset_name": source.get("dataset_name"),
                "source_split": source.get("split"),
                "shared_terms": sorted(intersection),
                "claim_term_coverage": round(score, 4),
                "heuristic_relation": relation,
                "rights_review_status": source.get("rights_review_status", "unknown"),
                "note": "Lexical similarity only; relation and factual accuracy require human review.",
            })

        candidates.sort(
            key=lambda item: (
                -item["claim_term_coverage"],
                item["source_id"],
                item["segment_id"],
            )
        )
        candidates = candidates[:maximum_evidence_per_claim]
        distinct_sources = {item["source_id"] for item in candidates}
        reviewed_claims.append({
            "claim_id": claim.get("claim_id"),
            "text": claim["text"],
            "original_source_id": claim.get("source_id"),
            "original_segment_id": claim.get("segment_id"),
            "evidence_candidates": candidates,
            "distinct_candidate_source_count": len(distinct_sources),
            "review_status": "evidence_candidates_found" if candidates else "no_matching_evidence_found",
            "verification_status": "unverified",
            "warning": (
                "Repeated or lexically similar text is not independent confirmation. "
                "No truth score is calculated."
            ),
        })

    output = {
        "schema_version": 1,
        "pipeline": "aurora_evidence_review_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_bundle_sha256": _hash(Path(bundle_path).read_text(encoding="utf-8")),
        "method": {
            "name": "claim_term_coverage",
            "minimum_overlap": minimum_overlap,
            "maximum_evidence_per_claim": maximum_evidence_per_claim,
            "negation_handling": "simple marker mismatch flags a possible conflict signal",
            "source_independence": "not established; distinct source IDs are only counted",
            "truth_verification": "not performed",
            "confidence_score": "not produced",
            "training_eligibility": "not granted",
        },
        "reviewed_claims": reviewed_claims,
        "summary": {
            "claim_count": len(reviewed_claims),
            "claims_with_evidence_candidates": sum(bool(x["evidence_candidates"]) for x in reviewed_claims),
            "claims_without_evidence_candidates": sum(not bool(x["evidence_candidates"]) for x in reviewed_claims),
            "all_claims_unverified": all(x["verification_status"] == "unverified" for x in reviewed_claims),
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
