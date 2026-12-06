from __future__ import annotations

import json
from pathlib import Path

from aurora import wikibooks_knowledge as wk


def test_collects_text_with_revision_provenance_and_no_training_approval(tmp_path: Path, monkeypatch):
    content = "A useful educational explanation. " * 20
    payload = {
        "query": {
            "pages": [{
                "pageid": 123,
                "title": "Introduction to Biology",
                "fullurl": "https://en.wikibooks.org/wiki/Introduction_to_Biology",
                "extract": content,
                "revisions": [{"revid": 456, "timestamp": "2026-01-01T00:00:00Z"}],
            }]
        }
    }
    monkeypatch.setattr(wk, "_api_json", lambda _url: payload)
    monkeypatch.setattr(wk.time, "sleep", lambda _seconds: None)
    report = wk.collect_wikibooks(tmp_path, topics=["biology"], languages=("en",))
    rows = [json.loads(line) for line in (tmp_path / "wikibooks-knowledge.jsonl").read_text().splitlines()]
    assert report["records"] == 1
    assert rows[0]["content"]
    assert rows[0]["revision_id"] == 456
    assert rows[0]["training_approved"] is False
    assert rows[0]["metadata_only"] is False


def test_rejects_invalid_language_and_unbounded_topics(tmp_path: Path):
    try:
        wk.collect_wikibooks(tmp_path, topics=["biology"], languages=("../bad",))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid language code should be rejected")
    try:
        wk.collect_wikibooks(tmp_path, topics=["x" * 121], languages=("en",))
    except ValueError:
        pass
    else:
        raise AssertionError("oversized topic should be rejected")


def test_deduplicates_same_content_across_results(tmp_path: Path, monkeypatch):
    payload = {"query": {"pages": [
        {"pageid": 1, "title": "A", "extract": "Same educational content. " * 20,
         "revisions": [{"revid": 10}]},
        {"pageid": 2, "title": "B", "extract": "Same educational content. " * 20,
         "revisions": [{"revid": 20}]},
    ]}}
    monkeypatch.setattr(wk, "_api_json", lambda _url: payload)
    monkeypatch.setattr(wk.time, "sleep", lambda _seconds: None)
    report = wk.collect_wikibooks(tmp_path, topics=["science"], languages=("en",))
    assert report["records"] == 1


def test_default_language_coverage_includes_major_global_language_projects():
    assert {"en", "es", "fr", "de", "pt", "sw", "ar", "zh", "hi", "ja", "ko", "id"} <= set(wk.LANGUAGES)
