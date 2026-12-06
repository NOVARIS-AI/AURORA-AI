import json
from aurora.cc0_wikidata_corpus import build_cc0_wikidata_corpus

LICENSE_URL="https://creativecommons.org/publicdomain/zero/1.0/"

def _record(i):
    statements=[{"property":"P31","property_label":"instance of","rank":"normal","mainsnak":{"datavalue":{"type":"wikibase-entityid","value":{"id":"Q11344"}},},"value_entity_label":"chemical compound","qualifiers":{}},
                {"property":"P279","property_label":"subclass of","rank":"normal","mainsnak":{"datavalue":{"type":"string","value":"scientific concept " * 40}},"qualifiers":{},"references":[{"snaks":{"P854":[{"datavalue":{"value":"https://example.org/reference"}}]}}]}]
    statements += [{"property":f"P{300+i+j}","property_label":"related property","rank":"normal","mainsnak":{"datavalue":{"type":"string","value":("well-described scientific statement " * 20)+str(j)}},"qualifiers":{}} for j in range(8)]
    return {"source":"Wikidata","source_id":f"wikidata:Q{2000+i}","entity_id":f"Q{2000+i}","entity_url":f"https://www.wikidata.org/wiki/Q{2000+i}","label":f"Science concept {i}","description":"A scientific concept with a clear educational description.","aliases":[],"statements":statements,"reference_urls":["https://example.org/reference"],"license":"CC0-1.0 for Wikidata structured data","license_url":LICENSE_URL}

def test_corpus_uses_readable_text_and_preserves_hashed_structured_sidecar(tmp_path):
    source=tmp_path/"wikidata.jsonl"
    source.write_text("\n".join(json.dumps(_record(i)) for i in range(12))+"\n",encoding="utf-8")
    root=tmp_path/"corpus"
    build_cc0_wikidata_corpus(source,root,minimum_samples=12)
    manifest=json.loads((root/"manifest.json").read_text())
    sample=manifest["samples"][0]
    training_text=(root/sample["path"]).read_text()
    assert "Entity: Science concept" in training_text
    assert "instance of (P31): chemical compound (Q11344)" in training_text
    assert "Knowledge status: community-maintained" in training_text
    sidecar_path=root/sample["metadata_record_path"]
    sidecar=json.loads(sidecar_path.read_text())
    assert sidecar["statements"][1]["reference_urls"]==["https://example.org/reference"]
    assert sample["metadata_record_sha256"]
    assert sidecar["license"]=="CC0-1.0"
