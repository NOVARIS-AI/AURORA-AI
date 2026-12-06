import json
from aurora.research_metadata import collect_research_metadata
from aurora.wiktionary_knowledge import collect_wiktionary

def test_wiktionary_collector_preserves_provenance_and_no_training(tmp_path,monkeypatch):
    import aurora.wiktionary_knowledge as w
    def fake(params,timeout=20):
        if params.get("list")=="search":
            return {"query":{"search":[{"title":"test"}]}}
        return {"query":{"pages":[{"pageid":7,"title":"test","fullurl":"https://en.wiktionary.org/wiki/test","extract":"A sample definition.","revisions":[{"revid":9,"timestamp":"2026-01-01T00:00:00Z"}]}]}}
    monkeypatch.setattr(w,"_api",fake);monkeypatch.setattr(w.time,"sleep",lambda _:None)
    report=collect_wiktionary(tmp_path,["sample"],1,0.2)
    row=json.loads((tmp_path/"wiktionary-knowledge.jsonl").read_text().splitlines()[0])
    assert report["entries_collected"]==1
    assert row["revision_id"]==9 and row["attribution_required"] is True
    assert row["source"] == "Wiktionary" and row["provider"] == "wiktionary_en"
    assert row["training_approved"] is False and report["training_started"] is False

def test_research_metadata_is_metadata_only_and_deduplicated(tmp_path,monkeypatch):
    import aurora.research_metadata as m
    def fake(url):
        if "openalex" in url:
            return {"results":[{"id":"https://openalex.org/W1","title":"Paper","authorships":[],"open_access":{"is_oa":True}}]}
        return {"message":{"items":[{"DOI":"10.1/example","title":["Paper"],"author":[]}]}}
    monkeypatch.setattr(m,"_get",fake);monkeypatch.setattr(m.time,"sleep",lambda _:None)
    report=collect_research_metadata(tmp_path,["science"],2)
    rows=[json.loads(x) for x in (tmp_path/"research-metadata.jsonl").read_text().splitlines()]
    assert report["metadata_records"]==2
    assert all(r["metadata_only"] and not r["full_text_fetched"] for r in rows)
    assert report["training_approved"] is False

def test_bounds_are_enforced(tmp_path):
    import pytest
    with pytest.raises(ValueError): collect_wiktionary(tmp_path,["x"],201)
    with pytest.raises(ValueError): collect_research_metadata(tmp_path,["x"],101)
