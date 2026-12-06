import json
from aurora.institutional_metadata import collect_institutional_metadata

def test_institutional_adapters_preserve_metadata_only_and_rights_pending(tmp_path,monkeypatch):
    import aurora.institutional_metadata as m
    def fake_json(url):
        if "ntrs.nasa.gov" in url:
            return {"results":[{"id":"202600001","title":"NASA test","authors":["A. Author"],"publicationYear":2026}]}
        if "esearch.fcgi" in url:
            return {"esearchresult":{"idlist":["123"]}}
        return {"result":{"123":{"bookid":"NBK123","title":"NIH test","authors":[{"name":"B. Author"}],"pubdate":"2025"}}}
    def fake_request(url,accept="application/json"):
        return b'<html><a href="/publications/example-report">NIST example report</a></html>'
    monkeypatch.setattr(m,"_json",fake_json)
    monkeypatch.setattr(m,"_request",fake_request)
    monkeypatch.setattr(m.time,"sleep",lambda _:None)
    report=collect_institutional_metadata(tmp_path,["biology"],2)
    rows=[json.loads(x) for x in (tmp_path/"institutional-metadata.jsonl").read_text().splitlines()]
    assert {r["provider"] for r in rows}=={"nasa_ntrs","nist_publications","nih_bookshelf"}
    assert all(r["metadata_only"] and not r["full_text_fetched"] for r in rows)
    assert all(r["training_status"]=="not_assessed_not_approved" for r in rows)
    assert report["training_approved"] is False and report["training_started"] is False

def test_institutional_limits(tmp_path):
    import pytest
    from aurora.institutional_metadata import collect_institutional_metadata
    with pytest.raises(ValueError):collect_institutional_metadata(tmp_path,["x"],21)
