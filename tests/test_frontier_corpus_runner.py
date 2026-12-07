import hashlib
import json

from scripts.run_frontier_corpus_isolated import verify_output


def _write_valid_output(root):
    root.mkdir(parents=True, exist_ok=True)
    payload = b'{"text":"verified sample"}'
    digest = hashlib.sha256(payload).hexdigest()
    (root / "sample.json").write_bytes(payload + b"\n")
    manifest = {
        "schema_version": 1,
        "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "records": [{
            "artifact_ref": "sample.json",
            "content_sha256": digest,
            "source_context": {
                "dataset_id": "org/sample",
                "revision": "a" * 40,
            },
        }],
    }
    report = {
        "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "rows_staged": 1,
        "sources_staged": 1,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "report.json").write_text(json.dumps(report), encoding="utf-8")


def test_verify_output_accepts_complete_hash_verified_artifacts(tmp_path):
    _write_valid_output(tmp_path)
    valid, detail = verify_output(tmp_path)
    assert valid is True
    assert "1 staged sample files" in detail


def test_verify_output_rejects_corrupt_artifact(tmp_path):
    _write_valid_output(tmp_path)
    (tmp_path / "sample.json").write_text('{"text":"tampered"}\n', encoding="utf-8")
    valid, detail = verify_output(tmp_path)
    assert valid is False
    assert "hash mismatch" in detail


def test_verify_output_rejects_manifest_report_count_mismatch(tmp_path):
    _write_valid_output(tmp_path)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    report["rows_staged"] = 2
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    valid, detail = verify_output(tmp_path)
    assert valid is False
    assert "row count" in detail


def test_verify_output_rejects_path_traversal(tmp_path):
    _write_valid_output(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    manifest["records"][0]["artifact_ref"] = "../sample.json"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    valid, detail = verify_output(tmp_path)
    assert valid is False
    assert "unsafe artifact path" in detail



def test_verify_output_rejects_empty_corpus(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "records": [],
    }), encoding="utf-8")
    (tmp_path / "report.json").write_text(json.dumps({
        "pipeline": "AURORA_FRONTIER_STREAM_V1",
        "rows_staged": 0,
        "sources_staged": 0,
    }), encoding="utf-8")
    valid, detail = verify_output(tmp_path)
    assert valid is False
    assert "zero staged rows" in detail
