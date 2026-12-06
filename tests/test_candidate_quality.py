from aurora.candidate_quality import triage_candidate


def test_excludes_eval_and_synthetic_sensitive_candidates():
    base = {
        "dataset_id": "org/synthetic-sensitive-data-in-source-code",
        "dataset_url": "https://huggingface.co/datasets/org/example",
        "revision_or_version": "abc123",
        "metadata_status": "captured",
        "license_claimed_by_card": "cc-by-4.0",
        "tags": ["code"],
        "task_categories": [],
        "inferred_modalities": ["code", "text"],
    }
    result = triage_candidate(base)
    assert result["disposition"] == "exclude_from_foundation_pretraining"
    assert "synthetic_sensitive" in result["exclusion_reasons"]
    assert result["training_approved"] is False


def test_complete_metadata_only_prioritises_rights_review_not_training():
    result = triage_candidate({
        "dataset_id": "org/educational-mathematics",
        "dataset_url": "https://huggingface.co/datasets/org/educational-mathematics",
        "revision_or_version": "abc123",
        "metadata_status": "captured",
        "license_claimed_by_card": "cc-by-4.0",
        "tags": ["math"],
        "task_categories": [],
        "inferred_modalities": ["mathematics", "text"],
    })
    assert result["disposition"] == "prioritise_for_rights_review"
    assert result["rights_status"] == "pending"
    assert result["training_approved"] is False


def test_benchmark_is_not_prioritised_for_pretraining():
    result = triage_candidate({
        "dataset_id": "org/math-benchmark",
        "revision_or_version": "abc123",
        "metadata_status": "captured",
        "license_claimed_by_card": "cc-by-4.0",
        "tags": ["math"],
        "task_categories": ["benchmark"],
        "inferred_modalities": ["mathematics"],
    })
    assert result["disposition"] == "exclude_from_foundation_pretraining"
