import json

import pytest

from aurora.huggingface_ecosystem import (
    HuggingFaceEcosystemError,
    build_huggingface_ecosystem_report,
    load_huggingface_ecosystem,
)


CATALOG = "configs/aurora-huggingface-ecosystem.json"


def test_catalog_covers_non_corpus_hugging_face_capabilities():
    catalog = load_huggingface_ecosystem(CATALOG)
    ids = {item["id"] for item in catalog["capabilities"]}
    assert {
        "model_research", "libraries_and_components", "spaces_prototypes",
        "inference_benchmarking", "evaluation_and_leaderboards", "compute_jobs",
        "artifact_versioning", "documentation_and_collaboration",
    } <= ids


def test_report_is_planning_only_and_never_launches_jobs_or_training():
    report = build_huggingface_ecosystem_report(CATALOG)
    assert report["capability_count"] == 8
    assert report["safety_and_execution"] == {
        "remote_api_calls_made": False,
        "models_downloaded": False,
        "remote_jobs_launched": False,
        "paid_compute_enabled": False,
        "training_authorized": False,
        "weights_changed": False,
        "corpus_ingestion_performed": False,
    }


def test_catalog_rejects_automatic_compute_enablement(tmp_path):
    source = json.loads(open(CATALOG, encoding="utf-8").read())
    source["capabilities"] = [
        {**item, "status": "enabled"} if item["id"] == "compute_jobs" else item
        for item in source["capabilities"]
    ]
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(HuggingFaceEcosystemError):
        load_huggingface_ecosystem(path)


def test_catalog_rejects_training_authorization(tmp_path):
    source = json.loads(open(CATALOG, encoding="utf-8").read())
    source["policy"]["no_training_authorization_is_granted"] = False
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(HuggingFaceEcosystemError):
        load_huggingface_ecosystem(path)
