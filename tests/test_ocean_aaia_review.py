import hashlib
import json

from scripts.prepare_ocean_aaia_review import main


def test_review_worksheet_binds_exact_staged_page_hash(tmp_path, monkeypatch):
    page = tmp_path / "page.txt"
    page.write_text("A small public research page.\\n", encoding="utf-8")
    digest = hashlib.sha256(page.read_bytes()).hexdigest()
    captured_hash = hashlib.sha256(page.read_text(encoding="utf-8").rstrip("\\n").encode("utf-8")).hexdigest()
    manifest = tmp_path / "crawl-manifest.json"
    manifest.write_text(json.dumps({
        "documents": [{
            "url": "https://example.org/page",
            "title": "Example",
            "fetched_at": "2026-12-05T00:00:00+00:00",
            "content_sha256": captured_hash,
            "staged_text_path": str(page),
        }]
    }), encoding="utf-8")
    output = tmp_path / "review.json"
    monkeypatch.setattr("sys.argv", [
        "prepare_ocean_aaia_review", "--manifest", str(manifest), "--output", str(output)
    ])
    assert main() == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    candidate = payload["candidates"][0]
    assert candidate["evidence"]["content_sha256"] == digest
    assert candidate["evidence"]["human_review"] == "pending"
    assert candidate["kind"] == "knowledge_candidate"
