from aurora import wikidata_knowledge as wk


def test_entity_payloads_are_collected_in_batches(tmp_path, monkeypatch):
    identifiers = [f"Q{i}" for i in range(1, 56)]
    monkeypatch.setattr(wk, "_search_entities", lambda term, limit: identifiers[:limit])

    calls = []

    def fake_api(params):
        calls.append(params)
        ids = params["ids"].split("|")
        return {
            "entities": {
                identifier: {
                    "labels": {"en": {"value": f"Entity {identifier}"}},
                    "descriptions": {"en": {"value": "A test entity"}},
                    "aliases": {"en": []},
                    "claims": {},
                    "sitelinks": {},
                }
                for identifier in ids
            }
        }

    monkeypatch.setattr(wk, "_api_request", fake_api)
    monkeypatch.setattr(wk.time, "sleep", lambda seconds: None)

    report = wk.collect_wikidata_knowledge(
        output_dir=tmp_path,
        topics=["biology"],
        max_entities=55,
        results_per_topic=10,
        pause_seconds=0.25,
    )

    assert report["entities_requested"] == 55
    assert report["entities_stored"] == 55
    assert len(calls) == 2
    assert [len(call["ids"].split("|")) for call in calls] == [50, 5]
    assert calls[0]["action"] == "wbgetentities"
    assert calls[0]["props"] == "labels|descriptions|aliases|claims|sitelinks"
