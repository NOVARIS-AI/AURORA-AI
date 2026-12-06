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
