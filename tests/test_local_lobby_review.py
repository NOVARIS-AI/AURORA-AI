import json

import pytest

from aurora.local_lobby_review import (
    LocalLobbyReviewError,
    validate_local_assessment,
    validate_local_endpoint,
    review_lobby,
)


def _sources():
    return [{
        "source_id": "s1",
        "title": "Example source",
        "url": "https://example.org/report",
        "source_type": "primary",
        "content_sha256": "a" * 64,
        "text": "The report states that the experiment began in 2024.",
    }]


def test_only_loopback_model_endpoints_are_allowed():
    assert validate_local_endpoint("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validate_local_endpoint("http://localhost:11434/") == "http://localhost:11434"
    with pytest.raises(LocalLobbyReviewError, match="Only a model running"):
        validate_local_endpoint("https://api.example.com/v1")


@pytest.mark.parametrize("endpoint", [
    "file:///tmp/model", "http://user:pass@127.0.0.1:11434",
    "http://127.0.0.1:11434?token=x",
])
def test_rejects_unsafe_endpoint_shapes(endpoint):
    with pytest.raises(LocalLobbyReviewError):
        validate_local_endpoint(endpoint)


def test_validates_exact_quote_and_real_source_id():
    result = validate_local_assessment({
        "verdict": "supports",
        "rationale": "The staged source directly states the date.",
        "evidence": [{
            "source_id": "s1",
            "stance": "supports",
            "quote": "The report states that the experiment began in 2024.",
        }],
    }, claim_id="c1", sources=_sources())
    assert result["review_status"] == "single_model_provisional_citations_validated"
    assert result["training_eligibility"] == "not_granted"


def test_rejects_hallucinated_sources_and_quotes():
    with pytest.raises(LocalLobbyReviewError, match="unknown lobby source"):
        validate_local_assessment({
            "verdict": "supports", "rationale": "Evidence.", "evidence": [{
                "source_id": "made-up", "stance": "supports", "quote": "made-up"
            }]
        }, claim_id="c1", sources=_sources())
    with pytest.raises(LocalLobbyReviewError, match="exactly occur"):
        validate_local_assessment({
            "verdict": "supports", "rationale": "Evidence.", "evidence": [{
                "source_id": "s1", "stance": "supports", "quote": "The report says 2025."
            }]
        }, claim_id="c1", sources=_sources())


def test_insufficient_assessment_can_have_no_quotes():
    result = validate_local_assessment({
        "verdict": "insufficient", "rationale": "The source does not address the claim.",
        "evidence": [],
    }, claim_id="c1", sources=_sources())
    assert result["verdict"] == "insufficient"


def test_review_pipeline_never_grants_training(tmp_path, monkeypatch):
    import aurora.local_lobby_review as review
    lobby = tmp_path / "lobby.json"
    lobby.write_text(json.dumps({
        "claims": [{
            "claim_id": "c1", "text": "The experiment began in 2024.",
            "origin_source_id": "s1",
        }],
        "sources": _sources(),
    }), encoding="utf-8")
    monkeypatch.setattr(review, "call_local_model", lambda *args, **kwargs: {
        "verdict": "supports",
        "rationale": "The source directly states this.",
        "evidence": [{
            "source_id": "s1", "stance": "supports",
            "quote": "The report states that the experiment began in 2024.",
        }],
    })
    result = review.review_lobby(
        str(lobby), str(tmp_path / "review.json"), model="test-local-model"
    )
    assert result["assessed_count"] == 1
    assert result["policy"]["provider_api_used"] is False
    assert result["policy"]["training_eligibility"] == "not_granted"
    saved = json.loads((tmp_path / "review.json").read_text(encoding="utf-8"))
    assert saved["assessments"][0]["truth_status"] == "unverified"
