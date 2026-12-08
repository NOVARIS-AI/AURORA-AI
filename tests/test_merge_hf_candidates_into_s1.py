from __future__ import annotations

import hashlib
import json

from scripts.merge_hf_candidates_into_s1 import merge_hf_candidates_into_s1


def _write_fixture(tmp_path, *, raw=b"hello world", media_type="text/plain"):
    s1 = tmp_path / "aurora_s1_corpus"
    (s1 / "shards").mkdir(parents=True)
    (s1 / "aurora_s1_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "total_samples": 1,
        "capability_lane_count": 1,
        "record_schema": ["id", "lane", "modality", "text", "media_paths", "metadata"],
        "lanes": [{
            "lane": "text_language", "modality": "text", "sample_count": 1,
            "shard_path": "shards/text_language_shard_0000.jsonl",
            "status": "staged", "training_candidate": False,
        }],
        "policy": {"training_authorized": False, "training_started": False},
    }), encoding="utf-8")
    (s1 / "shards/text_language_shard_0000.jsonl").write_text(json.dumps({
        "id": "existing", "lane": "text_language", "modality": "text",
        "text": "existing sample", "media_paths": [], "metadata": {},
    }) + "\n", encoding="utf-8")
    staging = tmp_path / "data/hf-payload-candidates/staging"
    staging.mkdir(parents=True)
    (staging / "sample.bin").write_bytes(raw)
    candidate_manifest = tmp_path / "data/hf-payload-candidates/manifest.json"
    candidate_manifest.parent.mkdir(parents=True, exist_ok=True)
    candidate_manifest.write_text(json.dumps({
        "purpose": "aurora_multimodal_candidate_staging",
        "records": [{
            "sample_id": "hub-sample-1",
            "source_id": "huggingface:org/data@" + "a" * 40,
            "modality": "text",
            "artifact_ref": "sample.bin",
            "media_type": media_type,
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "metadata": {
                "source_lane": "text_language", "source_repo": "org/data",
                "source_revision": "a" * 40, "license_claim": "MIT",
            },
        }],
        "training_approved": False,
        "training_started": False,
    }), encoding="utf-8")
    return candidate_manifest, staging, s1


def test_merges_text_candidate_into_existing_s1_shard_without_approval(tmp_path):
    manifest, staging, s1 = _write_fixture(tmp_path)
    report = merge_hf_candidates_into_s1(manifest, staging, s1)
    output = json.loads((s1 / "aurora_s1_manifest.json").read_text())
    rows = [json.loads(line) for line in (s1 / "shards/text_language_shard_0000.jsonl").read_text().splitlines()]
    assert report["merged_samples"] == 1
    assert report["total_samples"] == 2
    assert len(rows) == 2
    assert rows[1]["id"] == "hub-sample-1"
    assert rows[1]["text"] == "hello world"
    assert rows[1]["metadata"]["training_authorized"] is False
    assert output["policy"]["training_authorized"] is False
    assert output["policy"]["training_started"] is False


def test_merges_binary_payload_as_media_reference(tmp_path):
    manifest, staging, s1 = _write_fixture(tmp_path, raw=b"\x89PNG\r\n", media_type="image/png")
    report = merge_hf_candidates_into_s1(manifest, staging, s1)
    rows = [json.loads(line) for line in (s1 / "shards/text_language_shard_0000.jsonl").read_text().splitlines()]
    row = rows[-1]
    assert report["merged_samples"] == 1
    assert row["text"] == ""
    assert row["media_paths"][0]["media_type"] == "image/png"
    reference = row["media_paths"][0]["reference"]
    assert row["media_paths"][0]["reference_root"] == "s1_corpus"
    assert (s1 / reference).read_bytes() == (staging / "sample.bin").read_bytes()
    assert (s1 / reference).resolve().is_relative_to(s1.resolve())


def test_rejects_changed_payload_hash(tmp_path):
    manifest, staging, s1 = _write_fixture(tmp_path)
    (staging / "sample.bin").write_bytes(b"tampered")
    report = merge_hf_candidates_into_s1(manifest, staging, s1)
    assert report["merged_samples"] == 0
    assert report["rejected_samples"][0]["reason"] == "sha256_mismatch"
    assert report["total_samples"] == 1



def test_rejects_candidate_id_already_present_in_s1(tmp_path):
    manifest, staging, s1 = _write_fixture(tmp_path)
    candidate = json.loads(manifest.read_text())
    candidate["records"][0]["sample_id"] = "existing"
    candidate["records"][0]["content_sha256"] = hashlib.sha256(b"hello world").hexdigest()
    manifest.write_text(json.dumps(candidate))
    report = merge_hf_candidates_into_s1(manifest, staging, s1)
    assert report["merged_samples"] == 0
    assert report["rejected_samples"][0]["reason"] == "missing_or_duplicate_id"
    assert report["total_samples"] == 1
