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
    assert result["truth_status"] == "not_established"
    assert result["human_review_required"] is False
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
    assert result["truth_status"] == "not_established"


def test_same_independence_group_is_not_double_counted():
    result = assess_claim({
        "claim_id": "c3",
        "claim": "A claim.",
        "evidence": [
            evidence("A", "wire.example", "supports", "primary", "same-wire"),
            evidence("B", "www.wire.example", "supports", "secondary", "pretend-independent"),
        ],
    })
    assert result["direct_independent_source_groups"] == 1
    assert result["status"] == "provisional_support"


def test_no_evidence_is_insufficient_and_report_never_approves_training():
    report = build_claim_verification_report([{
        "claim_id": "c4", "claim": "An unsupported claim.", "evidence": []
    }])
    assert report["claims"][0]["status"] == "insufficient_evidence"
    assert report["all_claims_truth_not_established"] is True
    assert report["training_eligibility"] == "not_granted"


def test_invalid_http_url_and_hash_are_rejected():
    item = evidence("A", "bad.example", "supports")
    item["url"] = "http://bad.example"
    with pytest.raises(ClaimVerificationError):
        assess_claim({"claim_id": "c5", "claim": "Claim", "evidence": [item]})



def test_strong_independent_refutation_routes_to_bad_information_candidate():
    result = assess_claim({
        "claim_id": "c6",
        "claim": "A testable claim contradicted by evidence.",
        "evidence": [
            evidence("A", "primary.example", "refutes", "primary"),
            evidence("B", "independent.example", "refutes", "secondary"),
        ],
    })
    assert result["status"] == "corroborated_refutation"
    assert result["knowledge_bucket"] == "bad_information_candidate"
    assert result["confidence_band"] == "strong_evidence_against"
    assert result["human_review_required"] is False
    assert result["training_eligibility"] == "not_granted"


def test_unsupported_claim_is_unverified_not_automatically_bad():
    result = assess_claim({
        "claim_id": "c7",
        "claim": "A claim with no evidence either way.",
        "evidence": [],
    })
    assert result["knowledge_bucket"] == "unverified_information"
    assert result["confidence_band"] == "insufficient"


def test_automated_claim_report_does_not_require_human_review():
    report = build_claim_verification_report([{
        "claim_id": "c8", "claim": "A disputed claim.",
        "evidence": [
            evidence("A", "one.example", "supports", "primary"),
            evidence("B", "two.example", "refutes", "primary"),
        ],
    }])
    assert report["human_review_required"] is False
    assert report["claims"][0]["knowledge_bucket"] == "disputed_information"


def test_caller_cannot_split_one_host_into_fake_independent_groups():
    result = assess_claim({
        "claim_id": "c9",
        "claim": "A claim repeated on one publisher domain.",
        "evidence": [
            evidence("A", "publisher.example", "supports", "primary", "group-one"),
            evidence("B", "publisher.example", "supports", "secondary", "group-two"),
        ],
    })
    assert result["direct_independent_source_groups"] == 1
    assert result["status"] == "provisional_support"
    assert result["evidence"][1]["supplied_independence_group_untrusted"] == "group-two"


def test_identical_evidence_hashes_on_different_hosts_are_not_independent():
    first = evidence("A", "primary.example", "supports", "primary")
    second = evidence("B", "repost.example", "supports", "secondary")
    second["content_sha256"] = first["content_sha256"]
    result = assess_claim({"claim_id": "c10", "claim": "Copied evidence.", "evidence": [first, second]})
    assert result["hostname_direct_source_groups"] == 2
    assert result["unique_direct_evidence_hashes"] == 1
    assert result["direct_independent_source_groups"] == 1
    assert result["status"] == "provisional_support"


def test_minimum_independent_sources_cannot_be_lowered_below_two():
    with pytest.raises(ClaimVerificationError, match="at least 2"):
        assess_claim({"claim_id": "c11", "claim": "Claim.", "evidence": []}, minimum_independent_sources=1)


def test_boolean_is_not_accepted_as_source_threshold():
    with pytest.raises(ClaimVerificationError, match="integer of at least 2"):
        assess_claim({"claim_id": "c12", "claim": "Claim.", "evidence": []}, minimum_independent_sources=True)
