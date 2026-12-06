import json
from aurora import open_docs_knowledge as docs


def test_collects_only_allowlisted_repo_docs_and_never_approves_training(tmp_path, monkeypatch):
    def fake_json(url):
        if "/repos/" in url and "/git/trees/" not in url:
            repo = url.split("/repos/", 1)[1]
            lic = "PSF-2.0" if repo == "python/cpython" else ("MIT" if repo == "rust-lang/book" else "BSD-3-Clause")
            return {"default_branch": "main", "license": {"spdx_id": lic}}
        repo = url.split("/repos/", 1)[1].split("/git/trees/", 1)[0]
        prefix = {"python/cpython": "Doc/", "numpy/numpy": "doc/", "django/django": "docs/", "rust-lang/book": "src/"}[repo]
        return {"sha": "abc123", "truncated": False, "tree": [
            {"type": "blob", "path": prefix + "tutorial.rst", "size": 500},
            {"type": "blob", "path": prefix + "_static/ignored.rst", "size": 500},
            {"type": "blob", "path": "vendor/not-doc.txt", "size": 500},
        ]}
    monkeypatch.setattr(docs, "_github_json", fake_json)
    monkeypatch.setattr(docs, "_raw_text", lambda url: "A detailed official documentation explanation. " * 12)
    monkeypatch.setattr(docs.time, "sleep", lambda _: None)
    report = docs.collect_open_docs(tmp_path, per_repository=1)
    rows = [json.loads(line) for line in (tmp_path / "open-docs-knowledge.jsonl").read_text().splitlines()]
    assert report["records"] == 4
    assert all(row["training_approved"] is False for row in rows)
    assert all(row["full_text_fetched"] is True for row in rows)
    assert all(row["license"] in {"PSF-2.0", "BSD-3-Clause", "MIT"} for row in rows)
    assert all("_static" not in row["repository_path"] for row in rows)


def test_skips_unknown_or_unapproved_repository_license(tmp_path, monkeypatch):
    def fake_json(url):
        if "/git/trees/" in url:
            return {"sha": "x", "truncated": False, "tree": []}
        return {"default_branch": "main", "license": {"spdx_id": "NOASSERTION"}}
    monkeypatch.setattr(docs, "_github_json", fake_json)
    monkeypatch.setattr(docs.time, "sleep", lambda _: None)
    report = docs.collect_open_docs(tmp_path)
    assert report["records"] == 0
    assert all(item["status"] == "skipped_unapproved_or_unknown_repository_license" for item in report["repositories"])


def test_rejects_truncated_repository_tree(tmp_path, monkeypatch):
    def fake_json(url):
        if "/git/trees/" in url:
            return {"sha": "x", "truncated": True, "tree": []}
        return {"default_branch": "main", "license": {"spdx_id": "PSF-2.0"}}
    monkeypatch.setattr(docs, "_github_json", fake_json)
    monkeypatch.setattr(docs.time, "sleep", lambda _: None)
    report = docs.collect_open_docs(tmp_path)
    assert report["records"] == 0
    assert any("truncated" in item["error"] for item in report["errors"])
