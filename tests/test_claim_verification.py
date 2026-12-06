import pytest

from aurora.claim_verification import (
    ClaimVerificationError,
    assess_claim,
    build_claim_verification_report,
)


def evidence(source_id, host, stance, source_type="secondary", group=None):
    return {
        "source_id": source_id,
        "url": f"https://{host}/article",
        "content_sha256": (source_id[0].lower() * 64),
        "stance": stance,
        "source_type": source_type,
        "excerpt": f"Evidence excerpt from {source_id}.",
        "independence_group": group or host,
    }


def test_two_independent_sources_and_primary_source_are_only_corroboration_signal():
    result = assess_claim({
        "claim_id": "c1",
        "claim": "A testable factual claim.",
        "evidence": [
            evidence("A", "primary.example", "supports", "primary"),
            evidence("B", "independent.example", "supports", "secondary"),
        ],
    })
    assert result["status"] == "corroborated_support"
    assert result["truth_status"] == "unverified"
    assert result["human_fact_review"] == "required"
    assert result["training_eligibility"] == "not_granted"


def test_conflicting_sources_are_preserved_as_contested():
    result = assess_claim({
        "claim_id": "c2",
        "claim": "A disputed factual claim.",
        "evidence": [
            evidence("A", "one.example", "supports", "primary"),
            evidence("B", "two.example", "refutes", "primary"),
        ],
    })
    assert result["status"] == "contested"
    assert len(result["evidence"]) == 2
    assert result["truth_status"] == "unverified"


def test_same_independence_group_is_not_double_counted():
    result = assess_claim({
        "claim_id": "c3",
        "claim": "A claim.",
        "evidence": [
            evidence("A", "wire.example", "supports", "primary", "same-wire"),
            evidence("B", "repost.example", "supports", "secondary", "same-wire"),
        ],
    })
    assert result["direct_independent_source_groups"] == 1
    assert result["status"] == "provisional_support"


def test_no_evidence_is_insufficient_and_report_never_approves_training():
    report = build_claim_verification_report([{
        "claim_id": "c4", "claim": "An unsupported claim.", "evidence": []
    }])
    assert report["claims"][0]["status"] == "insufficient_evidence"
    assert report["all_claims_unverified"] is True
    assert report["training_eligibility"] == "not_granted"


def test_invalid_http_url_and_hash_are_rejected():
    item = evidence("A", "bad.example", "supports")
    item["url"] = "http://bad.example"
    with pytest.raises(ClaimVerificationError):
        assess_claim({"claim_id": "c5", "claim": "Claim", "evidence": [item]})


def test_human_review_routes_false_or_misleading_claims_to_bad_information():
    result = assess_claim({
        "claim_id": "c6",
        "claim": "A claim reviewed and found misleading.",
        "evidence": [evidence("A", "source.example", "supports", "secondary")],
        "human_review": {
            "decision": "misleading",
            "reviewer_id": "reviewer-01",
            "reviewed_at": "2026-12-06T12:00:00Z",
            "rationale": "The source omits essential context and the full record contradicts its framing.",
        },
    })
    assert result["knowledge_bucket"] == "bad_information"
    assert result["human_review"]["decision"] == "misleading"
    assert result["truth_status"] == "human_reviewed"
    assert result["training_eligibility"] == "not_granted"


def test_human_review_routes_verified_claim_to_verified_knowledge():
    result = assess_claim({
        "claim_id": "c7",
        "claim": "A claim checked against authoritative evidence.",
        "evidence": [],
        "human_review": {
            "decision": "verified_true",
            "reviewer_id": "reviewer-02",
            "reviewed_at": "2026-12-06T12:00:00Z",
            "rationale": "Checked against the cited primary record and independent supporting evidence.",
        },
    })
    assert result["knowledge_bucket"] == "verified_knowledge"
    assert result["human_fact_review"] == "completed_recorded"


def test_human_review_routes_unsupported_claim_to_uncertain_not_false():
    result = assess_claim({
        "claim_id": "c8",
        "claim": "A claim with insufficient evidence.",
        "evidence": [],
        "human_review": {
            "decision": "unsupported",
            "reviewer_id": "reviewer-03",
            "reviewed_at": "2026-12-06T12:00:00Z",
            "rationale": "The available material does not establish this claim.",
        },
    })
    assert result["knowledge_bucket"] == "uncertain_information"


def test_invalid_human_review_decision_is_rejected():
    with pytest.raises(ClaimVerificationError):
        assess_claim({
            "claim_id": "c9",
            "claim": "A claim.",
            "evidence": [],
            "human_review": {
                "decision": "probably_true",
                "reviewer_id": "reviewer-04",
                "reviewed_at": "2026-12-06",
                "rationale": "Not an allowed review outcome.",
            },
        })