import json
import xml.etree.ElementTree as ET
from aurora.preprint_metadata import collect_arxiv_metadata, collect_europe_pmc_metadata


def test_arxiv_metadata_only_preserves_version_and_rights_pending(tmp_path, monkeypatch):
    import aurora.preprint_metadata as m
    xml = b"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry><id>https://arxiv.org/abs/2601.12345v2</id><title> Example paper </title>
      <published>2026-01-01T00:00:00Z</published><updated>2026-02-01T00:00:00Z</updated>
      <author><name>A. Author</name></author><category term="cs.AI"/>
      <arxiv:primary_category term="cs.AI"/><arxiv:doi>10.1234/example</arxiv:doi>
      <summary>Must not be persisted</summary></entry></feed>"""
    monkeypatch.setattr(m, "_read", lambda *args: xml)
    monkeypatch.setattr(m.time, "sleep", lambda _: None)
    report = collect_arxiv_metadata(tmp_path, ["machine learning"], 2)
    row = json.loads((tmp_path / "arxiv-metadata.jsonl").read_text().splitlines()[0])
    assert row["source_id"].endswith("v2")
    assert row["authors"] == ["A. Author"]
    assert row["abstract_fetched"] is False and row["full_text_fetched"] is False
    assert "summary" not in row and row["training_status"] == "not_assessed_not_approved"
    assert report["training_approved"] is False


def test_europe_pmc_metadata_only_keeps_open_access_distinct_from_rights(tmp_path, monkeypatch):
    import aurora.preprint_metadata as m
    payload = {"resultList": {"result": [{
        "source": "PMC", "id": "123", "pmcid": "PMC123", "title": "Study",
        "authorString": "A. Author, B. Author", "pubYear": "2025",
        "isOpenAccess": "Y", "inEPMC": "Y", "license": "CC BY"
    }]}}
    requested = []
    def fake_read(url, *args):
        requested.append(url)
        return json.dumps(payload).encode()
    monkeypatch.setattr(m, "_read", fake_read)
    monkeypatch.setattr(m.time, "sleep", lambda _: None)
    report = collect_europe_pmc_metadata(tmp_path, ["biology"], 1)
    row = json.loads((tmp_path / "europe-pmc-metadata.jsonl").read_text().splitlines()[0])
    from urllib.parse import parse_qs, urlparse
    query_params = parse_qs(urlparse(requested[0]).query)
    assert query_params["resultType"] == ["core"]
    assert query_params["query"] == ["(biology) AND OPEN_ACCESS:Y AND IN_EPMC:Y"]
    assert row["license_metadata_source"].startswith("Europe PMC core result")
    assert row["is_open_access"] is True
    assert row["item_license"] == "CC BY"
    assert row["full_text_fetched"] is False
    assert row["item_level_license_check_required"] is True
    assert report["training_approved"] is False


def test_research_metadata_limits_are_enforced(tmp_path):
    import pytest
    import aurora.preprint_metadata as m
    with pytest.raises(ValueError):
        m.collect_arxiv_metadata(tmp_path, ["x"], 21)
    with pytest.raises(ValueError):
        m.collect_europe_pmc_metadata(tmp_path, ["x"], 21)
