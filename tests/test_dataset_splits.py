import pytest

from aurora.dataset_splits import DatasetSplitError, validate_dataset_splits


def fixture_data():
    records = [
        {"sample_id": "a", "source_id": "source-a"},
        {"sample_id": "b", "source_id": "source-b"},
        {"sample_id": "c", "source_id": "source-c"},
    ]
    intake = {
        "results": [
            {"sample_id": item["sample_id"], "status": "aaia_approved_staged_for_modality_adapter"}
            for item in records
        ]
    }
    assignments = [
        {"sample_id": "a", "split": "train"},
        {"sample_id": "b", "split": "validation"},
        {"sample_id": "c", "split": "test"},
    ]
    return records, intake, assignments


def test_valid_splits_are_complete_and_source_isolated():
    records, intake, assignments = fixture_data()
    report = validate_dataset_splits(records, intake, assignments)
    assert report["source_isolated"] is True
    assert report["split_counts"] == {"train": 1, "validation": 1, "test": 1}


def test_source_overlap_is_rejected():
    records, intake, assignments = fixture_data()
    records[1]["source_id"] = "source-a"
    with pytest.raises(DatasetSplitError, match="Source leakage"):
        validate_dataset_splits(records, intake, assignments)


def test_missing_split_or_unapproved_sample_is_rejected():
    records, intake, assignments = fixture_data()
    with pytest.raises(DatasetSplitError, match="missing"):
        validate_dataset_splits(records, intake, assignments[:2])
    intake["results"][0]["status"] = "blocked"
    with pytest.raises(DatasetSplitError, match="exactly match"):
        validate_dataset_splits(records, intake, assignments)
