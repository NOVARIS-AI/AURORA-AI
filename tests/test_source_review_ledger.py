import json

from aurora.source_review_ledger import create_source_review_ledger


def test_ledger_groups_sources_without_granting_training_approval(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "records": [
            {"sample_id": "a", "source_id": "dataset@rev1", "source_context": {
                "dataset_id": "dataset", "dataset_url": "https://example.org/dataset",
                "revision": "rev1", "split": "train", "license_claim": "unknown"}},
            {"sample_id": "b", "source_id": "dataset@rev1", "source_context": {
                "dataset_id": "dataset", "dataset_url": "https://example.org/dataset",
                "revision": "rev1", "split": "train", "license_claim": "unknown"}},
        ],
    }), encoding="utf-8")
    output = tmp_path / "reviews" / "ledger.json"
    ledger = create_source_review_ledger(manifest, output)
    assert ledger["source_count"] == 1
    assert ledger["staged_source_count"] == 1
    assert ledger["catalogue_source_count"] == 0
    assert ledger["sample_count"] == 2
    assert ledger["sources"][0]["sample_ids"] == ["a", "b"]
    assert ledger["sources"][0]["review_status"] == "pending"
    assert ledger["training_authorized"] is False
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "review_pending"


def test_ledger_includes_all_registry_collections_as_pending_discovery_items(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "records": []}), encoding="utf-8")
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({
        "schema_version": 1,
        "user_master_directory": [{"id": "new-data", "name": "New data", "source_identifier": "org/data",
                                   "source_url": "https://huggingface.co/datasets/org/data",
                                   "source_kind": "dataset_or_data_portal", "lane": "text_language",
                                   "supplied_by": "user_master_directory_2026-12-07",
                                   "license_status": "unverified", "training_eligible": False}],
        "previous_user_supplied_sources": [{"id": "old-code", "name": "Old code",
                                             "url": "https://github.com/example/repo",
                                             "supplied_by": "user_previous_source_list",
                                             "training_eligible": False}],
        "existing_staged_corpus_sources": [{"id": "staged-source", "name": "Staged",
                                             "url": "https://huggingface.co/datasets/org/old"}],
    }), encoding="utf-8")
    ledger = create_source_review_ledger(manifest, tmp_path / "ledger.json", registry)
    assert ledger["staged_source_count"] == 0
    assert ledger["catalogue_source_count"] == 3
    assert ledger["source_count"] == 3
    assert {x["collection_group"] for x in ledger["catalogue_sources"]} == {
        "new_master_directory", "previous_user_supplied_sources", "existing_staged_corpus_sources"
    }
    assert all(x["review_status"] == "pending" and x["training_eligible"] is False
               for x in ledger["catalogue_sources"])
    assert ledger["training_authorized"] is False
