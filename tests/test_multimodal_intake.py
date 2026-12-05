import hashlib
import json

from aurora.learning_gate import build_learning_gate_report
from aurora.multimodal_intake import prepare_multimodal_batch


def _approved_report(content_hash):
    candidate = {
        "candidate_id": "approved-image-1",
        "kind": "traditional_training_data",
        "evidence": {
            "source_and_version": "owner-provided test fixture v1",
            "content_sha256": content_hash,
            "provenance": "synthetic test fixture",
            "permission_basis": "created for this test",
            "privacy_review": "passed",
            "safety_review": "passed",
            "quality_review": "passed",
            "human_review": "approved",
            "evaluation_plan": "held-out fixture test",
        },
    }
    return build_learning_gate_report([candidate])


def _record(raw, artifact_ref="images/example.png"):
    return {
        "sample_id": "img-1",
        "modality": "images",
        "source_id": "fixture-source",
        "artifact_ref": artifact_ref,
        "media_type": "image/png",
        "content_sha256": hashlib.sha256(raw).hexdigest(),
        "metadata": {"width": 10, "height": 10},
    }


def test_intake_requires_exact_aaia_receipt_and_hash(tmp_path):
    root = tmp_path / "stage"
    (root / "images").mkdir(parents=True)
    raw = b"not decoded in this stage"
    (root / "images/example.png").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [_record(raw)]}), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(_approved_report(hashlib.sha256(raw).hexdigest())), encoding="utf-8")

    report = prepare_multimodal_batch(manifest, staging_root=root, aaia_report_path=gate)
    assert report["approved_staged_count"] == 1
    assert report["results"][0]["status"] == "aaia_approved_staged_for_modality_adapter"
    assert report["training_started"] is False


def test_intake_blocks_hash_mismatch(tmp_path):
    root = tmp_path / "stage"
    (root / "images").mkdir(parents=True)
    (root / "images/example.png").write_bytes(b"changed")
    record = _record(b"original")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(_approved_report(record["content_sha256"])), encoding="utf-8")

    report = prepare_multimodal_batch(manifest, staging_root=root, aaia_report_path=gate)
    assert report["approved_staged_count"] == 0
    assert "SHA-256" in report["results"][0]["errors"][0]


def test_intake_blocks_path_traversal_even_with_valid_gate(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    raw = b"safe bytes"
    record = _record(raw, "../outside.png")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(_approved_report(record["content_sha256"])), encoding="utf-8")

    report = prepare_multimodal_batch(manifest, staging_root=root, aaia_report_path=gate)
    assert report["approved_staged_count"] == 0
    assert "relative path" in report["results"][0]["errors"][0]


def test_intake_checks_json_container_without_executing_code(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    raw = b'{"safe": true}'
    (root / "sample.json").write_bytes(raw)
    record = {
        "sample_id": "json-1", "modality": "code", "source_id": "fixture",
        "artifact_ref": "sample.json", "media_type": "application/json",
        "content_sha256": hashlib.sha256(raw).hexdigest(),
        "metadata": {"language_or_schema": "json"},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(_approved_report(record["content_sha256"])), encoding="utf-8")

    report = prepare_multimodal_batch(manifest, staging_root=root, aaia_report_path=gate)
    assert report["approved_staged_count"] == 1
    assert report["results"][0]["structure"]["json_top_level"] == "object"


def test_intake_blocks_inconsistent_csv_rows(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    raw = b"a,b\n1,2\n3\n"
    (root / "table.csv").write_bytes(raw)
    record = {
        "sample_id": "table-1", "modality": "tables", "source_id": "fixture",
        "artifact_ref": "table.csv", "media_type": "text/csv",
        "content_sha256": hashlib.sha256(raw).hexdigest(),
        "metadata": {"row_count": 2, "columns": ["a", "b"]},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(_approved_report(record["content_sha256"])), encoding="utf-8")

    report = prepare_multimodal_batch(manifest, staging_root=root, aaia_report_path=gate)
    assert report["approved_staged_count"] == 0
    assert "inconsistent column" in report["results"][0]["errors"][0].lower()


def test_intake_rejects_symlinked_artifact(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    target = tmp_path / "outside.txt"
    target.write_bytes(b"external")
    (root / "link.txt").symlink_to(target)
    record = {
        "sample_id": "text-1", "modality": "text", "source_id": "fixture",
        "artifact_ref": "link.txt", "media_type": "text/plain",
        "content_sha256": hashlib.sha256(b"external").hexdigest(),
        "metadata": {"encoding": "utf-8"},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(_approved_report(record["content_sha256"])), encoding="utf-8")

    report = prepare_multimodal_batch(manifest, staging_root=root, aaia_report_path=gate)
    assert report["approved_staged_count"] == 0
    assert "Symlinks" in report["results"][0]["errors"][0]
