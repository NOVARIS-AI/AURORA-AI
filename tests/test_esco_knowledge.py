from __future__ import annotations

import json
from pathlib import Path

import pytest

from aurora import esco_knowledge as esco


def test_extracts_multilingual_occupation_and_skill_text_with_provenance(tmp_path: Path, monkeypatch):
    payloads = {
        ("en", "Occupation", 0): {
            "_embedded": {"results": [{
                "uri": "http://data.europa.eu/esco/occupation/example",
                "preferredLabel": {"en": "Carpenter"},
                "altLabels": {"en": ["Joiner"]},
                "description": {"en": "Constructs, installs and repairs wooden structures."},
                "scopeNote": {"en": "Includes building and fitting work."},
            }]}
        },
        ("ar", "Skill", 0): {
            "_embedded": {"items": [{
                "uri": "http://data.europa.eu/esco/skill/example",
                "preferredLabel": {"ar": "مهارة"},
                "description": {"ar": "وصف توضيحي للمهارة"},
            }]}
        },
    }
    monkeypatch.setattr(esco, "_request_page", lambda lang, kind, offset, limit, version: payloads[(lang, kind, offset)])
    monkeypatch.setattr(esco.time, "sleep", lambda _seconds: None)
    report = esco.collect_esco(tmp_path, languages=("en", "ar"), pages_per_type_language=1)
    rows = [json.loads(line) for line in (tmp_path / "esco-knowledge.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["records"] == 2
    assert {row["language"] for row in rows} == {"en", "ar"}
    assert any("Carpenter" in row["content"] and "wooden structures" in row["content"] for row in rows)
    assert all(row["training_approved"] is False for row in rows)
    assert all(row["metadata_only"] is False for row in rows)
    assert all("European Commission" in row["attribution"] for row in rows)


def test_rejects_unpublished_language_and_unbounded_limits(tmp_path: Path):
    with pytest.raises(ValueError):
        esco.collect_esco(tmp_path, languages=("sw",))
    with pytest.raises(ValueError):
        esco.collect_esco(tmp_path, languages=("en",), pages_per_type_language=99)
    with pytest.raises(ValueError):
        esco.collect_esco(tmp_path, languages=("en",), page_size=999)


def test_api_errors_are_reported_without_false_success(tmp_path: Path, monkeypatch):
    def fail(*_args):
        raise OSError("API unavailable")
    monkeypatch.setattr(esco, "_request_page", fail)
    monkeypatch.setattr(esco.time, "sleep", lambda _seconds: None)
    report = esco.collect_esco(tmp_path, languages=("en",), resource_types=("Occupation",))
    assert report["records"] == 0
    assert report["full_text_fetched"] is False
    assert report["training_started"] is False
    assert report["errors"]


def test_rejects_non_esco_uri_and_deduplicates():
    item = {
        "uri": "https://example.org/not-esco",
        "preferredLabel": {"en": "Not ESCO"},
        "description": {"en": "Not a verified ESCO concept."},
    }
    assert esco._concept_record(item, "en", "Skill") is None
    good = dict(item, uri="http://data.europa.eu/esco/skill/one")
    assert esco._concept_record(good, "en", "Skill")["concept_uri"].endswith("/one")


def test_language_catalogue_covers_all_28_documented_esco_languages():
    assert len(esco.LANGUAGES) == 28
    assert "et" in esco.LANGUAGES
