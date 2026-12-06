import hashlib
import json

from aurora.knowledge_lobby import build_knowledge_lobby


def test_exposure_ledger_builds_lobby_with_verified_source_hash(tmp_path):
    crawl = tmp_path / "crawl"
    crawl.mkdir()
    raw = "A scientific report states that water boils at a defined temperature under standard pressure. " * 3
    (crawl / "page.txt").write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    observation = {
        "source": {
            "url": "https://example.org/report",
            "title": "Example report",
            "fetched_at": "2026-12-06T00:00:00Z",
            "evidence_role": "primary",
        },
        "content": {
            "sha256": digest,
            "artifact_ref": "page.txt",
            "statement_samples": [
                "A scientific report states that water boils at a defined temperature under standard pressure."
            ],
        },
        "classification": {"privacy_flags": []},
        "learning_routes": {"exposure": "available_for_retrieval_and_analysis"},
    }
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps(observation) + "\n", encoding="utf-8")
    output = build_knowledge_lobby(ledger, crawl_root=crawl, output_path=tmp_path / "lobby.json")
    assert output["source_count"] == 1
    assert output["claim_count"] == 1
    assert output["sources"][0]["content_sha256"] == digest
    assert output["claims"][0]["origin_source_id"] == output["sources"][0]["source_id"]
    assert output["policy"]["human_review_required"] is False
    assert output["policy"]["training_eligibility"] == "not_granted"


def test_privacy_quarantined_observations_are_not_added_to_lobby(tmp_path):
    crawl = tmp_path / "crawl"
    crawl.mkdir()
    (crawl / "page.txt").write_text("A sufficiently long source text for the test.", encoding="utf-8")
    raw = (crawl / "page.txt").read_bytes()
    observation = {
        "source": {"url": "https://example.org", "title": "x"},
        "content": {"sha256": hashlib.sha256(raw).hexdigest(), "artifact_ref": "page.txt", "statement_samples": []},
        "classification": {"privacy_flags": ["email_address_pattern"]},
        "learning_routes": {"exposure": "quarantined_privacy_review"},
    }
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps(observation) + "\n", encoding="utf-8")
    import pytest
    from aurora.knowledge_lobby import KnowledgeLobbyError
    with pytest.raises(KnowledgeLobbyError, match="No eligible"):
        build_knowledge_lobby(ledger, crawl_root=crawl, output_path=tmp_path / "lobby.json")
