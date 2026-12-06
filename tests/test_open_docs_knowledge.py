import json
from aurora import open_docs_knowledge as docs


def test_collects_only_allowlisted_repo_docs_and_never_approves_training(tmp_path, monkeypatch):
    repo_specs = {
        "python/cpython": ("PSF-2.0", "Doc/"),
        "numpy/numpy": ("BSD-3-Clause", "doc/"),
        "django/django": ("BSD-3-Clause", "docs/"),
        "rust-lang/book": ("MIT", "src/"),
        "scikit-learn/scikit-learn": ("BSD-3-Clause", "doc/"),
        "pandas-dev/pandas": ("BSD-3-Clause", "doc/"),
        "fastapi/fastapi": ("MIT", "docs/"),
        "rust-lang/rust-by-example": ("Apache-2.0", "src/"),
        "pytest-dev/pytest": ("MIT", "doc/"),
        "pallets/flask": ("BSD-3-Clause", "docs/"),
        "pydantic/pydantic": ("MIT", "docs/"),
        "seaborn/seaborn": ("BSD-3-Clause", "doc/"),
        "jupyter/notebook": ("BSD-3-Clause", "docs/"),
        "scipy/scipy": ("BSD-3-Clause", "doc/"),
    }

    def fake_json(url):
        if "/repos/" in url and "/git/trees/" not in url:
            repo = url.split("/repos/", 1)[1]
            lic, _ = repo_specs[repo]
            return {"default_branch": "main", "license": {"spdx_id": lic}}
        repo = url.split("/repos/", 1)[1].split("/git/trees/", 1)[0]
        _, prefix = repo_specs[repo]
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
    assert report["records"] == 14
    assert all(row["training_approved"] is False for row in rows)
    assert all(row["full_text_fetched"] is True for row in rows)
    assert all(row["privacy_status"] == "automated_pattern_screen_pending_candidate_pack" for row in rows)
    assert all(row["license"] in {spec[0] for spec in repo_specs.values()} for row in rows)
    assert all("_static" not in row["repository_path"] for row in rows)
    assert {row["repository"] for row in rows} == set(repo_specs)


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
