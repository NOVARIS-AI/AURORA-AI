import json

import pytest

from aurora.hf_hub_discovery import (
    HubDiscoveryError,
    discover_models,
    load_discovery_config,
)

CONFIG = "configs/aurora-hf-model-discovery.json"


def test_discovery_is_read_only_and_pins_immutable_revisions():
    def fake_get(url):
        assert url.startswith("https://huggingface.co/api/models?")
        return ([{
            "id": "org/research-model",
            "sha": "a" * 40,
            "pipeline_tag": "text-generation",
            "tags": ["pytorch", "text-generation"],
            "cardData": {"license": "apache-2.0"},
            "downloads": 42,
            "likes": 3,
        }], None)

    report = discover_models(CONFIG, get_json=fake_get, sleep=lambda _: None)
    assert report["candidate_count"] == 1
    candidate = report["candidates"][0]
    assert candidate["revision"] == "a" * 40
    assert candidate["license_claim"] == "apache-2.0"
    assert candidate["license_review_status"] == "unverified_claim_only"
    assert candidate["training_eligible"] is False
    assert report["execution_and_approval"]["model_files_downloaded"] is False
    assert report["execution_and_approval"]["training_authorized"] is False


def test_duplicate_repo_revision_is_deduplicated():
    def fake_get(url):
        return ([{"id": "org/model", "sha": "b" * 40}], None)
    report = discover_models(CONFIG, get_json=fake_get, sleep=lambda _: None)
    assert report["candidate_count"] == 1


def test_invalid_revision_is_not_admitted():
    def fake_get(url):
        return ([{"id": "org/model", "sha": "main"}], None)
    report = discover_models(CONFIG, get_json=fake_get, sleep=lambda _: None)
    assert report["candidate_count"] == 0


def test_rejects_unbounded_or_unsafe_config(tmp_path):
    source = json.loads(open(CONFIG, encoding="utf-8").read())
    source["queries"][0]["limit"] = 1000
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(HubDiscoveryError):
        load_discovery_config(path)


def test_rejects_training_authorization(tmp_path):
    source = json.loads(open(CONFIG, encoding="utf-8").read())
    source["training_authorized"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(HubDiscoveryError):
        load_discovery_config(path)


def test_failed_lane_is_reported_without_crashing_other_queries():
    calls = 0
    def fake_get(url):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HubDiscoveryError("temporary failure")
        return ([{"id": "org/model", "sha": "c" * 40}], None)
    report = discover_models(CONFIG, get_json=fake_get, sleep=lambda _: None)
    assert len(report["errors"]) == 1
    assert report["candidate_count"] == 1
