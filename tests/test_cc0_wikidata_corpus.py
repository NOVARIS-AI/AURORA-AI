import json
from pathlib import Path
import pytest
from aurora.cc0_wikidata_corpus import build_cc0_wikidata_corpus
from aurora.text_pretraining import load_corpus
from aurora.training_rights_gate import verify_training_rights

LICENSE_URL="https://creativecommons.org/publicdomain/zero/1.0/"

def _record(i,*,human=False,license="CC0-1.0 for Wikidata structured data"):
    statements=[{"property":"P31","rank":"normal","mainsnak":{"datavalue":{"value":{"id":"Q5" if human else "Q11344"}}},"qualifiers":{} }]
    statements += [{"property":f"P{200+i+j}","rank":"normal","mainsnak":{"datavalue":{"type":"string","value":("scientific structured fact " * 12)+str(j)}},"qualifiers":{}} for j in range(8)]
    return {"source":"Wikidata","source_id":f"wikidata:Q{1000+i}","entity_id":f"Q{1000+i}","entity_url":f"https://www.wikidata.org/wiki/Q{1000+i}","label":f"Science concept {i}","description":"A scientific concept used in an educational reference corpus.","aliases":[],"statements":statements,"license":license,"license_url":LICENSE_URL}

def test_builds_cc0_only_exact_hash_source_isolated_corpus(tmp_path):
    source=tmp_path/"wikidata.jsonl"
    source.write_text("\n".join(json.dumps(_record(i)) for i in range(12))+"\n",encoding="utf-8")
    root=tmp_path/"corpus"
    report=build_cc0_wikidata_corpus(source,root,minimum_samples=12)
    manifest=json.loads((root/"manifest.json").read_text())
    rights=json.loads((root/"rights-clearance.json").read_text())
    assert report["sample_count"]==12
    assert set(report["split_counts"])=={"train","validation","test"}
    assert all(x["license"]=="CC0-1.0" and x["chatgpt_generated"] is False for x in manifest["samples"])
    samples,streams=load_corpus(root/"manifest.json",root)
    result=verify_training_rights(samples,root/"rights-clearance.json")
    assert result["cleared_sample_count"]==12
    assert result["legal_clearance_certified"] is False
    assert all(stream.numel>0 for stream in streams.values())
    assert rights["policy_notice"]

def test_excludes_human_entities_and_non_cc0_records(tmp_path):
    source=tmp_path/"wikidata.jsonl"
    rows=[_record(i) for i in range(6)]
    rows[0]=_record(0,human=True)
    rows[1]=_record(1,license="CC BY-SA")
    source.write_text("\n".join(json.dumps(x) for x in rows)+"\n",encoding="utf-8")
    with pytest.raises(ValueError,match="eligible records"):
        build_cc0_wikidata_corpus(source,tmp_path/"corpus",minimum_samples=5)

def test_rejects_insufficient_source_rows(tmp_path):
    source=tmp_path/"wikidata.jsonl"
    source.write_text(json.dumps(_record(1))+"\n",encoding="utf-8")
    with pytest.raises(ValueError,match="eligible records"):
        build_cc0_wikidata_corpus(source,tmp_path/"corpus",minimum_samples=3)

def test_duplicate_entities_are_not_reused_and_splits_remain_disjoint(tmp_path):
    source=tmp_path/"wikidata.jsonl"
    rows=[_record(i) for i in range(12)]
    rows.append(_record(0))
    source.write_text("\\n".join(json.dumps(x) for x in rows)+"\\n",encoding="utf-8")
    root=tmp_path/"corpus"
    report=build_cc0_wikidata_corpus(source,root,minimum_samples=12)
    manifest=json.loads((root/"manifest.json").read_text())
    ids=[row["sample_id"] for row in manifest["samples"]]
    assert len(ids)==len(set(ids))==12
    assert report["rejected"]["duplicate"]==1
    by_split={name:{row["source_id"] for row in manifest["samples"] if row["split"]==name}
              for name in ("train","validation","test")}
    assert by_split["train"].isdisjoint(by_split["validation"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["validation"].isdisjoint(by_split["test"])
