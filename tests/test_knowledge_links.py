import json
from aurora.knowledge_links import build_knowledge_graph, canonical_url, load_jsonl


def test_canonical_url_removes_fragment_and_normalizes_host():
    assert canonical_url("HTTP://Example.COM/a/#part") == "https://example.com/a"


def test_text_records_link_to_other_text_records_and_future_modalities():
    graph = build_knowledge_graph([
        ("wiki", [{"page_id": 1, "title": "Alpha", "source_url": "https://en.wikipedia.org/wiki/Alpha",
                   "external_links": ["https://www.wikidata.org/wiki/Q42", "https://cdn.example.org/photo.jpg"]}]),
        ("wikidata", [{"entity_id": "Q42", "label": "Alpha", "source_url": "https://www.wikidata.org/wiki/Q42"}])
    ])
    assert graph["summary"]["text_records"] == 2
    assert any(e["relation"] == "references_record" for e in graph["edges"])
    image_nodes = [n for n in graph["nodes"] if n["modality"] == "image"]
    assert len(image_nodes) == 1
    assert image_nodes[0]["metadata_only"] is True
    assert image_nodes[0]["binary_fetched"] is False
    assert graph["summary"]["training_approved"] is False


def test_unknown_links_are_preserved_as_metadata_resources():
    graph = build_knowledge_graph([("wiki", [{"page_id": 2, "source_url": "https://example.org/a",
                                               "reference_urls": ["https://example.org/paper.pdf"]}])])
    assert any(n["modality"] == "text_document" for n in graph["nodes"])
    assert graph["binary_assets_downloaded"] is False


def test_load_jsonl_rejects_non_object_records(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(["not", "object"]) + "\n", encoding="utf-8")
    try:
        load_jsonl(p)
    except ValueError as exc:
        assert "object" in str(exc)
    else:
        raise AssertionError("expected malformed record rejection")
