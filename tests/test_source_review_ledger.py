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
    assert ledger["sample_count"] == 2
    assert ledger["sources"][0]["sample_ids"] == ["a", "b"]
    assert ledger["sources"][0]["review_status"] == "pending"
    assert ledger["training_authorized"] is False
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "review_pending"
