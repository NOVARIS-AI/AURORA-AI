import hashlib
import json

from aurora.data_intelligence import prepare_data_intelligence_batch


def _record(sample_id, source_id, name, raw):
    return {
        "sample_id": sample_id, "source_id": source_id, "modality": "text",
        "artifact_ref": name, "media_type": "text/plain",
        "content_sha256": hashlib.sha256(raw).hexdigest(),
        "metadata": {"encoding": "utf-8"},
    }


def test_preparation_creates_pending_aaia_pack_and_groups_sources(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    a, b = b"Permissioned source one.", b"Permissioned source two."
    (root / "a.txt").write_bytes(a)
    (root / "b.txt").write_bytes(b)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [
        _record("a1", "source-a", "a.txt", a),
        _record("b1", "source-b", "b.txt", b),
    ]}), encoding="utf-8")
    review, report_path = tmp_path / "aaia-candidates.json", tmp_path / "report.json"
    report = prepare_data_intelligence_batch(
        manifest, staging_root=root, review_pack_path=review, report_path=report_path,
    )
    pack = json.loads(review.read_text(encoding="utf-8"))
    assert report["verified_unique_count"] == 2
    assert report["source_group_count"] == 2
    assert pack["approval_status"] == "not_approved"
    assert pack["candidates"][0]["evidence"]["automated_review"] == "pending"
    assert pack["candidates"][0]["kind"] == "traditional_training_data"
    assert report["training_started"] is False


def test_preparation_detects_exact_duplicate_bytes(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    raw = b"same content"
    (root / "one.txt").write_bytes(raw)
    (root / "two.txt").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [
        _record("one", "source-a", "one.txt", raw),
        _record("two", "source-b", "two.txt", raw),
    ]}), encoding="utf-8")
    report = prepare_data_intelligence_batch(
        manifest, staging_root=root,
        review_pack_path=tmp_path / "pack.json", report_path=tmp_path / "report.json",
    )
    assert report["verified_unique_count"] == 1
    assert report["duplicate_count"] == 1
    assert report["results"][1]["duplicate_of_sample_id"] == "one"


def test_preparation_blocks_hash_mismatch_and_path_traversal(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    (root / "safe.txt").write_bytes(b"actual")
    (tmp_path / "outside.txt").write_bytes(b"outside")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [
        _record("wrong", "source-a", "safe.txt", b"expected"),
        _record("escape", "source-b", "../outside.txt", b"outside"),
    ]}), encoding="utf-8")
    report = prepare_data_intelligence_batch(
        manifest, staging_root=root,
        review_pack_path=tmp_path / "pack.json", report_path=tmp_path / "report.json",
    )
    assert report["blocked_count"] == 2
    assert report["verified_unique_count"] == 0

def test_preparation_reports_unknown_modality_without_crashing(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [{
        "sample_id": "unknown", "source_id": "source-x", "modality": "made_up",
        "artifact_ref": "missing.bin", "media_type": "application/octet-stream",
        "content_sha256": "0" * 64, "metadata": {},
    }]}), encoding="utf-8")
    report = prepare_data_intelligence_batch(
        manifest, staging_root=root,
        review_pack_path=tmp_path / "pack.json", report_path=tmp_path / "report.json",
    )
    assert report["blocked_count"] == 1
    assert report["verified_unique_count"] == 0
    assert report["results"][0]["status"] == "blocked_invalid_metadata"


def test_preparation_flags_repetitive_text_for_automated_quality_checks(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    raw = ("echo " * 80).encode("utf-8")
    (root / "repeat.txt").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [
        _record("repeat", "source-repeat", "repeat.txt", raw),
    ]}), encoding="utf-8")
    report = prepare_data_intelligence_batch(
        manifest, staging_root=root,
        review_pack_path=tmp_path / "pack.json", report_path=tmp_path / "report.json",
    )
    assessment = report["results"][0]["preliminary_quality_assessment"]
    assert assessment["assessment"] == "needs_automated_quality_checks"
    assert any("repeated token" in warning for warning in assessment["warnings"])
    assert report["quality_signal_counts"]["needs_automated_quality_checks"] == 1
    pack = json.loads((tmp_path / "pack.json").read_text(encoding="utf-8"))
    assert pack["candidates"][0]["preliminary_quality_assessment"]["human_review_required"] is False


def test_binary_modalities_are_not_misclassified_by_text_heuristics(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    raw = b"\\x00\\x01\\x02binary payload"
    (root / "image.bin").write_bytes(raw)
    record = _record("binary", "source-image", "image.bin", raw)
    record["modality"] = "images"
    record["media_type"] = "image/png"
    record["metadata"] = {"width": 1, "height": 1}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    report = prepare_data_intelligence_batch(
        manifest, staging_root=root,
        review_pack_path=tmp_path / "pack.json", report_path=tmp_path / "report.json",
    )
    assert report["results"][0]["preliminary_quality_assessment"]["assessment"] == "not_assessed"
