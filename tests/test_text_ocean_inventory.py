import json
from aurora.text_ocean_inventory import build_text_ocean_inventory


def test_inventory_counts_providers_and_keeps_training_locked(tmp_path):
    root = tmp_path / "ocean"
    (root / "research").mkdir(parents=True)
    rows = [
        {"source_id": "openalex:1", "provider": "openalex", "metadata_only": True,
         "training_status": "not_assessed_not_approved"},
        {"source_id": "openalex:1", "provider": "openalex", "metadata_only": True},
        {"source_id": "pmc:1", "provider": "Europe PMC", "content_sha256": "a" * 64,
         "rights_status": "pending_exact_sample_permission_review",
         "privacy_status": "automated_screen_pass_requires_external_review",
         "training_approved": False},
    ]
    (root / "research" / "records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    report = build_text_ocean_inventory(root)
    assert report["totals"]["records_seen"] == 3
    assert report["unique_provider_names"] == 2
    assert report["duplicate_source_id_groups"] == 1
    assert report["totals"]["metadata_only_records"] == 2
    assert report["training_readiness"]["training_approved"] is False
    assert report["training_readiness"]["training_corpus_created"] is False


def test_inventory_reports_malformed_jsonl_without_crashing(tmp_path):
    root = tmp_path / "ocean"
    root.mkdir()
    (root / "broken.jsonl").write_text('{"source_id":"ok"}\n{bad json}\n', encoding="utf-8")
    report = build_text_ocean_inventory(root)
    assert report["totals"]["records_seen"] == 1
    assert report["totals"]["malformed_jsonl_rows"] == 1
    assert report["status"] == "inventory_completed_with_malformed_rows"


def test_inventory_handles_empty_ocean(tmp_path):
    root = tmp_path / "ocean"
    root.mkdir()
    report = build_text_ocean_inventory(root)
    assert report["totals"]["records_seen"] == 0
    assert report["status"] == "inventory_completed"
