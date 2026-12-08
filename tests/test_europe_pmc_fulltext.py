import hashlib
import json
from pathlib import Path
import pytest

import aurora.europe_pmc_fulltext as module
from aurora.europe_pmc_fulltext import ingest_europe_pmc_fulltext


def _metadata(path: Path, license="CC BY 4.0"):
    row = {
        "provider": "europe_pmc", "source_id": "europepmc:PMC:12345",
        "pmcid": "PMC12345", "title": "A research article",
        "authors": ["A. Author"], "doi": "10.1234/example",
        "publication_year": "2025", "is_open_access": True,
        "in_europe_pmc_full_text": True, "item_license": license,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def _xml(license_url="https://creativecommons.org/licenses/by/4.0/"):
    paragraphs = " ".join(["A detailed scientific explanation with methods and results."] * 18)
    return f"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
      <front><article-meta><title-group><article-title>Example title</article-title></title-group>
      <permissions><license xlink:href="{license_url}"><license-p>Creative Commons</license-p></license></permissions>
      <abstract><p>{paragraphs}</p></abstract></article-meta></front>
      <body><sec><title>Methods</title><p>{paragraphs}</p></sec>
      <sec><title>Results</title><p>{paragraphs}</p></sec>
      <fig><caption><p>Should not be included</p></caption></fig>
      <table-wrap><p>Should not be included</p></table-wrap></body>
      <back><ref-list><ref><p>Should not be included</p></ref></ref-list></back>
    </article>""".encode()


def test_stages_only_exact_license_match_and_keeps_rights_pending(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.jsonl"
    _metadata(metadata)
    monkeypatch.setattr(module, "_read_xml", lambda pmcid: _xml())
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    report = ingest_europe_pmc_fulltext(metadata, tmp_path / "out", max_articles=2)
    assert report["candidates_staged"] == 1
    record = json.loads((tmp_path / "out/fulltext-candidates.jsonl").read_text().splitlines()[0])
    text = (tmp_path / "out" / record["relative_path"]).read_text()
    assert "Example title" in text and "Methods" in text
    assert "Should not be included" not in text
    assert record["content_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert record["license"] == "CC-BY-4.0"
    assert record["training_approved"] is False
    assert record["rights_status"] == "pending_exact_sample_permission_review"
    assert report["policy"]["training_started"] is False


def test_rejects_metadata_license_without_matching_xml_license(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.jsonl"
    _metadata(metadata, "CC BY 4.0")
    monkeypatch.setattr(module, "_read_xml", lambda pmcid: _xml("https://creativecommons.org/licenses/by-nc/4.0/"))
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    report = ingest_europe_pmc_fulltext(metadata, tmp_path / "out")
    assert report["candidates_staged"] == 0
    assert report["rejections"][0]["reason"] == "article_xml_license_missing_or_mismatched"


def test_unsupported_license_never_fetches_xml(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.jsonl"
    _metadata(metadata, "CC BY-NC 4.0")
    def fail(_):
        raise AssertionError("Unsupported licence must not fetch full text")
    monkeypatch.setattr(module, "_read_xml", fail)
    report = ingest_europe_pmc_fulltext(metadata, tmp_path / "out")
    assert report["fulltext_requests"] == 0
    assert report["candidates_staged"] == 0


def test_obvious_personal_data_is_quarantined_without_saving_text(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.jsonl"
    _metadata(metadata)
    private_text = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
      <permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
      <body><p>Contact author at example.person@example.org for more information.</p>
      <p>""" + (b"Scientific context and discussion. " * 30) + b"""</p></body></article>"""
    monkeypatch.setattr(module, "_read_xml", lambda pmcid: private_text)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    report = ingest_europe_pmc_fulltext(metadata, tmp_path / "out")
    assert report["candidates_staged"] == 0
    assert report["rejections"][0]["reason"] == "privacy_screen_quarantine"
    assert not list((tmp_path / "out/candidates").glob("*.txt"))


def test_rejects_dtd_and_entity_declarations_even_after_large_prolog_padding(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.jsonl"
    _metadata(metadata)
    bad = b" " * 200_001 + b'<!DOCTYPE article [<!ENTITY x "boom">]><article/>'
    monkeypatch.setattr(module, "_read_xml", lambda pmcid: bad)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    report = ingest_europe_pmc_fulltext(metadata, tmp_path / "out")
    assert report["candidates_staged"] == 0
    assert report["errors"]


def test_rejects_article_batch_above_safe_limit(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    _metadata(metadata)
    with pytest.raises(ValueError, match="between 1 and 50"):
        ingest_europe_pmc_fulltext(metadata, tmp_path / "out", max_articles=51)
