import hashlib
import json

import pytest

from aurora.ocean_adipe_bridge import OceanBridgeError, convert_ocean_crawl_to_manifest


def _make_crawl(root, text="A useful public research page."):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    pages = root / "pages"
    pages.mkdir()
    relative = f"pages/{digest}.txt"
    (root / relative).write_text(text, encoding="utf-8")
    url = "https://docs.example.org/research"
    document = {
        "url": url, "host": "docs.example.org", "title": "Research",
        "fetched_at": "2026-12-05T00:00:00+00:00", "content_sha256": digest,
        "text": text, "crawl_depth": 0, "content_type": "text/html",
        "robots_allowed": True, "review_status": "raw_pending_aaia",
        "training_eligible": False, "staged_text_path": relative,
    }
    (root / "raw-ocean-corpus.jsonl").write_text(
        json.dumps(document) + "\n", encoding="utf-8",
    )
    manifest = {
        "schema_version": 1, "crawler": "aurora_knowledge_ocean_crawler_v1",
        "allowed_domains": ["example.org"], "document_count": 1,
        "documents": [{
            "url": url, "host": "docs.example.org", "title": "Research",
            "content_sha256": digest, "fetched_at": document["fetched_at"],
            "crawl_depth": 0, "staged_text_path": relative,
            "review_status": "raw_pending_aaia", "training_eligible": False,
        }],
        "raw_corpus_path": str(root / "raw-ocean-corpus.jsonl"),
    }
    path = root / "crawl-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_bridge_builds_provenance_preserving_unapproved_manifest(tmp_path):
    crawl = _make_crawl(tmp_path)
    output = tmp_path / "converted" / "manifest.json"
    report = convert_ocean_crawl_to_manifest(crawl, output_manifest_path=output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    record = payload["records"][0]
    assert report["record_count"] == 1
    assert record["modality"] == "text"
    assert record["source_id"] == "docs.example.org"
    assert record["source_context"]["source_url"] == "https://docs.example.org/research"
    assert record["source_context"]["permission_review"] == "pending_human_review"
    assert payload["approval_status"] == "not_approved"
    assert payload["training_eligible"] is False


def test_bridge_rejects_changed_staged_bytes(tmp_path):
    crawl = _make_crawl(tmp_path)
    page = next((tmp_path / "pages").glob("*.txt"))
    page.write_text("tampered content", encoding="utf-8")
    with pytest.raises(OceanBridgeError, match="does not match corpus text"):
        convert_ocean_crawl_to_manifest(crawl, output_manifest_path=tmp_path / "out.json")


def test_bridge_rejects_corpus_url_outside_allowlist(tmp_path):
    crawl = _make_crawl(tmp_path)
    corpus = tmp_path / "raw-ocean-corpus.jsonl"
    item = json.loads(corpus.read_text(encoding="utf-8"))
    item["url"] = "https://attacker.invalid/research"
    corpus.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(OceanBridgeError, match="not in the crawl allowlist"):
        convert_ocean_crawl_to_manifest(crawl, output_manifest_path=tmp_path / "out.json")

def test_ocean_manifest_flows_into_adipe_with_source_context(tmp_path):
    from aurora.data_intelligence import prepare_data_intelligence_batch

    crawl = _make_crawl(tmp_path)
    manifest_path = tmp_path / "converted" / "manifest.json"
    convert_ocean_crawl_to_manifest(crawl, output_manifest_path=manifest_path)
    review_pack = tmp_path / "aaia" / "candidates.json"
    report = prepare_data_intelligence_batch(
        manifest_path,
        staging_root=tmp_path,
        review_pack_path=review_pack,
        report_path=tmp_path / "aaia" / "report.json",
    )
    pack = json.loads(review_pack.read_text(encoding="utf-8"))
    candidate = pack["candidates"][0]
    assert report["verified_unique_count"] == 1
    assert candidate["sample"]["source_context"]["source_url"] == "https://docs.example.org/research"
    assert candidate["evidence"]["permission_basis"].startswith("PENDING_HUMAN_REVIEW")
    assert pack["approval_status"] == "not_approved"
