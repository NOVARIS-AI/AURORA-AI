from aurora import wikidata_knowledge as wk

def test_statement_labels_are_resolved_in_shared_batches(monkeypatch):
    calls=[]
    def fake_api(params):
        calls.append(params)
        ids=params["ids"].split("|")
        return {"entities":{identifier:{"labels":{"en":{"value":{"P31":"instance of","Q42":"Douglas Adams","P279":"subclass of"}[identifier]}}} for identifier in ids}}
    monkeypatch.setattr(wk,"_api_request",fake_api)
    records=[{"statements":[
        {"property":"P31","mainsnak":{"datavalue":{"value":{"id":"Q42"}}}},
        {"property":"P279","mainsnak":{"datavalue":{"value":{"id":"Q42"}}}},
    ]}]
    wk._enrich_statement_labels(records)
    assert len(calls)==1
    assert records[0]["statements"][0]["property_label"]=="instance of"
    assert records[0]["statements"][0]["value_entity_label"]=="Douglas Adams"

def test_statement_label_enrichment_is_bounded_to_500_ids(monkeypatch):
    calls=[]
    def fake_api(params):
        calls.append(params)
        return {"entities":{}}
    monkeypatch.setattr(wk,"_api_request",fake_api)
    records=[{"statements":[{"property":f"P{i}","mainsnak":{"datavalue":{"value":{"id":f"Q{i}"}}}} for i in range(600)]}]
    wk._enrich_statement_labels(records)
    assert len(calls)==10
    assert all(len(call["ids"].split("|"))<=50 for call in calls)
