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
    assert report["totals"]["records_with_text_payload"] == 0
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



def test_inventory_audits_candidate_pack_hashes_without_approving_training(tmp_path):
    import hashlib

    root = tmp_path / "ocean"
    candidates = root / "text-candidate-pack" / "candidates"
    candidates.mkdir(parents=True)
    payload = b"candidate text"
    (candidates / "sample.txt").write_bytes(payload)
    manifest = {
        "candidate_count": 1,
        "samples": [{
            "path": "candidates/sample.txt",
            "byte_count": len(payload),
            "content_sha256": hashlib.sha256(payload).hexdigest(),
            "training_approved": False,
        }],
    }
    (root / "text-candidate-pack" / "candidate-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    report = build_text_ocean_inventory(root)
    pack = report["candidate_pack"]
    assert pack["status"] == "read"
    assert pack["candidate_count"] == 1
    assert pack["candidate_bytes"] == len(payload)
    assert pack["hashes_verified"] == 1
    assert pack["hash_mismatches"] == 0
    assert pack["training_approved_count"] == 0
    assert report["training_readiness"]["training_approved"] is False


def test_inventory_flags_candidate_pack_hash_mismatch(tmp_path):
    root = tmp_path / "ocean"
    candidates = root / "text-candidate-pack" / "candidates"
    candidates.mkdir(parents=True)
    (candidates / "sample.txt").write_text("changed", encoding="utf-8")
    manifest = {
        "candidate_count": 1,
        "samples": [{
            "path": "candidates/sample.txt",
            "byte_count": 7,
            "content_sha256": "0" * 64,
            "training_approved": False,
        }],
    }
    (root / "text-candidate-pack" / "candidate-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    report = build_text_ocean_inventory(root)
    assert report["candidate_pack"]["hash_mismatches"] == 1
    assert report["candidate_pack"]["hashes_verified"] == 0


def test_inventory_counts_inline_and_safe_file_text_payloads_separately_from_fetch_flag(tmp_path):
    root = tmp_path / "ocean"
    source = root / "wikipedia"
    source.mkdir(parents=True)
    (source / "article.txt").write_text("A staged article body.", encoding="utf-8")
    rows = [
        {"source_id": "wiki:1", "content": "Inline article text."},
        {"source_id": "wiki:2", "relative_path": "article.txt"},
        {"source_id": "meta:1", "metadata_only": True, "title": "Metadata only"},
    ]
    (source / "records.jsonl").write_text(
        "".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8"
    )
    report = build_text_ocean_inventory(root)
    assert report["totals"]["records_with_text_payload"] == 2
    assert report["totals"]["full_text_fetched_records"] == 0
    assert report["totals"]["metadata_only_records"] == 1
