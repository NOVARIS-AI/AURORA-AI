import hashlib
import json

from aurora.frontier_readiness_audit import audit_frontier_training_readiness


def test_audit_reports_missing_approvals_without_promoting_rows(tmp_path):
    root = tmp_path / "staged"
    root.mkdir()
    artifact = {"text": "A useful training paragraph " * 8}
    artifact_path = root / "row-1.json"
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    raw = artifact_path.read_bytes()
    manifest = {
        "schema_version": 1,
        "training_approved": False,
        "records": [{
            "sample_id": "row-1",
            "source_id": "source-a",
            "family": "text_language",
            "modality": "text",
            "artifact_ref": "row-1.json",
            "artifact_sha256": hashlib.sha256(raw).hexdigest(),
            "source_context": {
                "rights_status": "pending",
                "privacy_status": "approved",
                "quality_status": "approved",
                "training_status": "pending",
            },
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = audit_frontier_training_readiness(manifest_path, root, context_bytes=32)

    assert report["rows_declared"] == 1
    assert report["rows_with_valid_artifacts"] == 1
    assert report["rows_with_text_view"] == 1
    assert report["rows_passing_four_source_context_gates"] == 0
    assert report["approved_text_bytes"] == 0
    assert report["training_authorized"] is False
    assert "rights_not_approved" in report["rejection_counts"]
    assert "training_not_approved" in report["rejection_counts"]
    assert report["status"] == "blocked"


def test_audit_rejects_artifact_hash_mismatch(tmp_path):
    root = tmp_path / "staged"
    root.mkdir()
    (root / "row.json").write_text(json.dumps({"text": "some text"}), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 1,
        "records": [{
            "source_id": "source-a",
            "artifact_ref": "row.json",
            "artifact_sha256": "0" * 64,
            "source_context": {
                "rights_status": "cleared", "privacy_status": "approved",
                "quality_status": "approved", "training_status": "approved",
            },
        }],
    }), encoding="utf-8")
    report = audit_frontier_training_readiness(manifest_path, root)
    assert report["rows_with_valid_artifacts"] == 0
    assert report["rejection_counts"]["artifact_hash_mismatch"] == 1
