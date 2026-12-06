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


def test_label_enrichment_failure_keeps_original_records(monkeypatch):
    def failing_api(params):
        raise wk.WikidataIntakeError("replica maxlag")

    monkeypatch.setattr(wk, "_api_request", failing_api)
    records = [{"label": "Example", "description": "A test record", "statements": [
        {"property": "P31", "mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}
    ]}]
    errors = wk._enrich_statement_labels(records)
    assert errors == ["replica maxlag"]
    assert records[0]["statements"][0]["property"] == "P31"
    assert "P31: Q5" in records[0]["content"]


def test_api_retries_wikidata_maxlag_and_respects_reported_delay(monkeypatch):
    payloads = [
        {"error": {"code": "maxlag", "lag": 34}},
        {"query": {"ok": True}},
    ]

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def geturl(self):
            return "https://www.wikidata.org/w/api.php"

        def read(self, limit):
            import json
            return json.dumps(self.payload).encode("utf-8")

    sleeps = []
    def fake_urlopen(request, timeout=20):
        return FakeResponse(payloads.pop(0))

    monkeypatch.setattr(wk.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(wk.time, "sleep", sleeps.append)
    assert wk._api_request({"action": "query"}) == {"query": {"ok": True}}
    assert sleeps == [36.0]
