from __future__ import annotations

import json

from scripts.run_build_aurora_s1_isolated import verify_output


def _fixture(tmp_path):
    root = tmp_path / "s1"
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True)
    row = {
        "id": "sample-1",
        "lane": "text_language",
        "modality": "text",
        "text": "A small sample",
        "media_paths": [],
        "metadata": {"training_status": "not_approved"},
    }
    shard = shard_dir / "text_language_shard_0000.jsonl"
    shard.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest = {
        "record_schema": ["id", "lane", "modality", "text", "media_paths", "metadata"],
        "total_samples": 1,
        "capability_lane_count": 1,
        "lanes": [{
            "lane": "text_language",
            "sample_count": 1,
            "shard_path": "shards/text_language_shard_0000.jsonl",
        }],
        "policy": {"training_authorized": False, "training_started": False},
    }
    (root / "aurora_s1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest, shard, row


def test_isolated_builder_verifier_accepts_complete_six_field_shards(tmp_path):
    root, _, _, _ = _fixture(tmp_path)
    valid, detail = verify_output(root)
    assert valid
    assert "verified 1 samples" in detail


def test_isolated_builder_verifier_rejects_sample_count_mismatch(tmp_path):
    root, manifest, _, _ = _fixture(tmp_path)
    manifest["lanes"][0]["sample_count"] = 2
    (root / "aurora_s1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    valid, detail = verify_output(root)
    assert not valid
    assert "sample count mismatch" in detail


def test_isolated_builder_verifier_rejects_duplicate_sample_ids(tmp_path):
    root, manifest, shard, row = _fixture(tmp_path)
    shard.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    manifest["lanes"][0]["sample_count"] = 2
    manifest["total_samples"] = 2
    (root / "aurora_s1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    valid, detail = verify_output(root)
    assert not valid
    assert "duplicate sample id" in detail


def test_isolated_builder_verifier_rejects_training_authorization(tmp_path):
    root, manifest, _, _ = _fixture(tmp_path)
    manifest["policy"]["training_authorized"] = True
    (root / "aurora_s1_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    valid, detail = verify_output(root)
    assert not valid
    assert "training authorization" in detail
