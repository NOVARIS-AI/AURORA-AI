import json

import pytest

from aurora.provider_review import (
    ProviderReviewError,
    aggregate_assessments,
    read_assessments,
    write_review,
)


def assessment(provider, verdict, source_id="paper-1"):
    return {
        "claim_id": "claim-1",
        "provider": provider,
        "provider_model": "example-model",
        "verdict": verdict,
        "rationale": "The cited passage is relevant but needs source checking.",
        "evidence": [{
            "source_id": source_id,
            "title": "Example paper",
            "publisher": "Example publisher",
            "published_at": "2024-01-01",
            "source_type": "primary",
            "url": "https://example.org/paper",
            "supports_claim": verdict == "supports",
        }],
    }


def test_provider_agreement_is_provisional_not_truth():
    result = aggregate_assessments([
        assessment("Provider A", "supports"),
        assessment("Provider B", "supports"),
    ])
    claim = result["claims"][0]
    assert claim["status"] == "provisional_provider_support"
    assert claim["truth_status"] == "unverified"
    assert claim["training_eligibility"] == "not_granted"
    assert claim["independence_status"] == "not_established"


def test_provider_disagreement_is_preserved():
    result = aggregate_assessments([
        assessment("Provider A", "supports"),
        assessment("Provider B", "refutes", "paper-2"),
    ])
    claim = result["claims"][0]
    assert claim["status"] == "provider_disagreement"
    assert claim["verdict_counts"] == {"refutes": 1, "supports": 1}


def test_one_provider_is_not_enough_by_default():
    result = aggregate_assessments([assessment("Provider A", "supports")])
    assert result["claims"][0]["status"] == "insufficient_provider_reviews"


def test_duplicate_provider_assessment_is_rejected():
    with pytest.raises(ProviderReviewError, match="Duplicate assessment"):
        aggregate_assessments([
            assessment("Provider A", "supports"),
            assessment("provider a", "refutes"),
        ])


def test_invalid_evidence_url_is_rejected():
    row = assessment("Provider A", "supports")
    row["evidence"][0]["url"] = "javascript:alert(1)"
    with pytest.raises(ProviderReviewError, match="HTTP"):
        aggregate_assessments([row])


def test_invalid_verdict_is_rejected():
    with pytest.raises(ProviderReviewError, match="Unsupported verdict"):
        aggregate_assessments([assessment("Provider A", "true")])


def test_jsonl_cli_helpers_round_trip(tmp_path):
    source = tmp_path / "reviews.jsonl"
    output = tmp_path / "review.json"
    rows = [assessment("Provider A", "supports"), assessment("Provider B", "supports")]
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = aggregate_assessments(read_assessments(source))
    write_review(output, result)
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["summary"]["assessment_count"] == 2
    assert loaded["summary"]["all_claims_unverified"] is True
