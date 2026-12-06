import json
from pathlib import Path

import pytest

from aurora.ai_knowledge_review import (
    AIKnowledgeReviewError,
    load_provider_config,
    validate_model_assessment,
)


def _sources():
    return [{
        "source_id": "s1",
        "text": "The official report states that the programme began in 2020.",
        "url": "https://example.org/report",
        "source_type": "primary",
        "content_sha256": "a" * 64,
    }]


def test_groq_is_default_openai_compatible_provider():
    config = load_provider_config({"GROQ_API_KEY": "not-used-in-config"})
    assert config[0]["name"] == "groq"
    assert config[0]["base_url"] == "https://api.groq.com/openai/v1"


def test_multiple_provider_configuration_is_loaded_without_api_keys():
    config = load_provider_config({
        "AURORA_REVIEW_PROVIDERS": json.dumps([
            {"name": "groq", "base_url": "https://api.groq.com/openai/v1",
             "model": "model-a", "api_key_env": "GROQ_API_KEY"},
            {"name": "second", "base_url": "https://second.example/v1",
             "model": "model-b", "api_key_env": "SECOND_KEY"},
        ])
    })
    assert [item["name"] for item in config] == ["groq", "second"]


def test_rejects_non_https_provider_endpoint():
    with pytest.raises(AIKnowledgeReviewError):
        load_provider_config({
            "AURORA_REVIEW_PROVIDERS": json.dumps([{
                "name": "unsafe", "base_url": "http://localhost:8080/v1",
                "model": "x", "api_key_env": "KEY",
            }])
        })


def test_model_assessment_requires_real_source_id_and_exact_quote():
    result = validate_model_assessment({
        "verdict": "refutes",
        "rationale": "The quoted primary report contradicts the claim.",
        "evidence": [{
            "source_id": "s1", "stance": "refutes",
            "quote": "The official report states that the programme began in 2020.",
        }],
    }, claim_id="c1", provider="groq", provider_model="model-a", sources=_sources())
    assert result["verdict"] == "refutes"
    assert result["evidence"][0]["source_id"] == "s1"


def test_rejects_hallucinated_source_and_quote():
    with pytest.raises(AIKnowledgeReviewError, match="unknown lobby source"):
        validate_model_assessment({
            "verdict": "refutes", "rationale": "No.", "evidence": [{
                "source_id": "invented", "stance": "refutes", "quote": "invented quote",
            }],
        }, claim_id="c1", provider="groq", provider_model="model-a", sources=_sources())
    with pytest.raises(AIKnowledgeReviewError, match="does not exactly occur"):
        validate_model_assessment({
            "verdict": "refutes", "rationale": "No.", "evidence": [{
                "source_id": "s1", "stance": "refutes", "quote": "A made-up quotation.",
            }],
        }, claim_id="c1", provider="groq", provider_model="model-a", sources=_sources())


def test_lobby_integration_keeps_missing_provider_key_unverified(tmp_path):
    from aurora.ai_knowledge_review import investigate_lobby
    lobby = tmp_path / "lobby.json"
    lobby.write_text(json.dumps({
        "schema_version": 1,
        "claims": [{"claim_id": "c1", "text": "Programme began in 2019."}],
        "sources": _sources(),
    }), encoding="utf-8")
    output = investigate_lobby(lobby, tmp_path / "result.json", env={
        "GROQ_MODEL": "model-a",
    })
    assert output["claims"][0]["knowledge_bucket"] == "unverified_information"
    assert output["summary"]["training_started"] is False


def test_one_available_provider_can_make_only_a_provisional_candidate(tmp_path, monkeypatch):
    import aurora.ai_knowledge_review as review
    lobby = tmp_path / "lobby.json"
    lobby.write_text(json.dumps({
        "schema_version": 1,
        "claims": [{"claim_id": "c1", "text": "Programme began in 2019."}],
        "sources": _sources(),
    }), encoding="utf-8")
    monkeypatch.setattr(review, "call_provider", lambda provider, **kwargs: {
        "claim_id": "c1",
        "provider": provider["name"],
        "provider_model": provider["model"],
        "verdict": "refutes",
        "rationale": "The source gives a different year.",
        "evidence": [{
            "source_id": "s1", "stance": "refutes",
            "excerpt": "The official report states that the programme began in 2020.",
            "url": "https://example.org/report",
            "source_type": "primary",
            "content_sha256": "a" * 64,
        }],
        "review_status": "ai_assessed_citations_validated",
    })
    env = {
        "GROQ_API_KEY": "test-key",
        "GROQ_MODEL": "model-a",
    }
    output = review.investigate_lobby(lobby, tmp_path / "result.json", env=env)
    item = output["claims"][0]
    assert item["knowledge_bucket"] == "bad_information_candidate"
    assert item["provider_status"] == "single_provider_provisional_refutation"
    assert item["assessment_strength"] == "single_provider_provisional"
    assert item["training_eligibility"] == "not_granted"
    assert output["summary"]["training_started"] is False
