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
