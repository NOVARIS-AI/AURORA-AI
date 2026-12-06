import pytest

from aurora.open_data_pipeline import OpenDataPipelineError, build_open_data_assessment


def test_dataset_card_license_never_auto_approves_training():
    discovery = {"datasets": [{
        "dataset_id": "publisher/example",
        "dataset_url": "https://huggingface.co/datasets/publisher/example",
        "revision_or_version": "abc123",
        "license_claimed_by_card": "cc-by-4.0",
    }]}
    catalog = {"resources": [{"id": "fineweb", "resource_type": "dataset", "license": "ODC-By-1.0"}]}
    report = build_open_data_assessment(discovery, catalog)
    assessment = report["dataset_assessments"][0]
    assert assessment["status"] == "blocked_pending_evidence"
    assert assessment["training_eligibility_granted"] is False
    assert assessment["legal_clearance_certified"] is False
    assert report["summary"]["training_eligible"] == 0
    assert report["summary"]["training_started"] is False


def test_catalogue_infrastructure_is_inventory_not_training_permission():
    report = build_open_data_assessment(
        {"datasets": []},
        {"resources": [
            {"id": "dolma_toolkit", "resource_type": "software", "license": "Apache-2.0", "status": "infrastructure_candidate_not_training_data"}
        ]},
    )
    assert report["catalogue_resource_count"] == 1
    assert report["dataset_assessments"] == []
    assert report["summary"]["training_eligible"] == 0


def test_malformed_discovery_is_rejected():
    with pytest.raises(OpenDataPipelineError, match="datasets list"):
        build_open_data_assessment({}, {"resources": []})


def test_runner_writes_combined_report_and_keeps_training_blocked(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from aurora import open_data_pipeline as pipeline

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({"resources": []}), encoding="utf-8")

    def fake_discovery(_catalog, *, output_dir, **_kwargs):
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        payload = {
            "datasets": [{
                "dataset_id": "sample/one",
                "dataset_url": "https://huggingface.co/datasets/sample/one",
                "revision_or_version": "deadbeef",
                "license_claimed_by_card": "cc-by-4.0",
            }]
        }
        (destination / "dataset-discovery.json").write_text(json.dumps(payload), encoding="utf-8")
        return {"datasets_discovered": 1, "training_started": False}

    monkeypatch.setattr(pipeline, "discover_and_prepare_datasets", fake_discovery)
    result = pipeline.run_open_data_pipeline(
        tmp_path / "discovery-catalog.json", policy_path, tmp_path / "out",
        max_datasets=1, sample_rows_per_dataset=1,
    )
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["summary"]["datasets_assessed"] == 1
    assert report["summary"]["blocked_pending_evidence"] == 1
    assert report["summary"]["training_eligible"] == 0
    assert report["summary"]["weights_changed"] is False
