import hashlib
import json

from aurora.text_source_volume_audit import audit_text_source_volume, _classify_license


def _pack(tmp_path, license_value):
    root = tmp_path / "pack"
    (root / "candidates").mkdir(parents=True)
    (root / "provenance").mkdir()
    content = ("A sufficiently long educational text sample. " * 12).encode()
    digest = hashlib.sha256(content).hexdigest()
    sample_id = "candidate-test"
    (root / "candidates" / f"{sample_id}.txt").write_bytes(content)
    sidecar = {
        "license": license_value,
        "source": "Example Source",
    }
    (root / "provenance" / f"{sample_id}.json").write_text(json.dumps(sidecar))
    manifest = {
        "schema_version": 1,
        "samples": [{
            "sample_id": sample_id,
            "source": "Example Source",
            "path": f"candidates/{sample_id}.txt",
            "provenance_path": f"provenance/{sample_id}.json",
            "content_sha256": digest,
            "byte_count": len(content),
            "license": license_value,
        }],
    }
    (root / "candidate-manifest.json").write_text(json.dumps(manifest))
    return root, len(content)


def test_license_screen_is_conservative_and_separates_attribution():
    assert _classify_license("CC0-1.0 for Wikidata structured data")[0] == "permissive_declared_candidate"
    assert _classify_license("Apache License 2.0")[0] == "permissive_declared_candidate"
    assert _classify_license("CC-BY-4.0")[0] == "attribution_required_candidate"
    assert _classify_license("CC-BY-SA-4.0")[0] == "share_alike_or_copyleft_not_in_fast_lane"
    assert _classify_license(None)[0] == "unknown_or_missing"


def test_volume_audit_verifies_exact_payload_and_never_authorizes_training(tmp_path):
    root, size = _pack(tmp_path, "CC0-1.0")
    report = audit_text_source_volume(root)
    assert report["payloads_hash_and_size_verified"] == 1
    assert report["volume"]["strict_permissive_declared_candidate_bytes"] == size
    assert report["policy"]["training_authorized"] is False
    assert report["policy"]["no_rights_receipts_created"] is True


def test_volume_audit_flags_tampered_candidate(tmp_path):
    root, _ = _pack(tmp_path, "MIT")
    (root / "candidates" / "candidate-test.txt").write_text("changed")
    report = audit_text_source_volume(root)
    assert report["integrity_issue_count"] == 1
    assert report["payloads_hash_and_size_verified"] == 0


def test_volume_audit_counts_cross_lane_memberships_without_double_counting_storage(tmp_path):
    root, size = _pack(tmp_path, "MIT")
    manifest_path = root / "candidate-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["samples"][0]["lane"] = "text_language"
    manifest["samples"][0]["source_memberships"] = [
        {"source_id": "Example Text", "lane": "text_language"},
        {"source_id": "Example Code", "lane": "code_software"},
    ]
    manifest_path.write_text(json.dumps(manifest))
    sidecar_path = root / manifest["samples"][0]["provenance_path"]
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["source_memberships"] = manifest["samples"][0]["source_memberships"]
    sidecar_path.write_text(json.dumps(sidecar))

    report = audit_text_source_volume(root)
    assert report["by_lane"]["text_language"]["unique_payloads"] == 1
    assert report["by_lane"]["code_software"]["unique_payloads"] == 1
    assert report["by_lane"]["text_language"]["bytes"] == size
    assert report["by_lane"]["code_software"]["bytes"] == size
    assert "overlap" in report["lane_accounting_note"]
