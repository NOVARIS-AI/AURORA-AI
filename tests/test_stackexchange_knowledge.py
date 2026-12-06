import json
from aurora import stackexchange_knowledge as se

def test_html_to_text_removes_markup_and_scripts():
    assert se._plain("<p>Hello <b>world</b></p><script>secret()</script>",100) == "Hello world"

def test_collect_keeps_licence_and_never_approves_training(tmp_path,monkeypatch):
    def fake(site,endpoint,params):
        if endpoint=="search/advanced":
            return {"items":[{"question_id":11,"body":"<p>"+"A useful explanation. "*8+"</p>","title":"A test question","link":"https://example.org/q/11","content_license":"CC BY-SA 4.0","score":5,"answer_count":1,"accepted_answer_id":22,"creation_date":1,"last_activity_date":2}]}
        return {"items":[{"answer_id":22,"question_id":11,"body":"<p>"+"An accepted explanation. "*8+"</p>","content_license":"CC BY-SA 4.0","score":3,"link":"https://example.org/a/22"}]}
    monkeypatch.setattr(se,"_api",fake); monkeypatch.setattr(se.time,"sleep",lambda _:None)
    report=se.collect_stackexchange_text(tmp_path,["biology"],max_topics=1,per_topic=1,sites=("biology",))
    rows=[json.loads(x) for x in (tmp_path/"stackexchange-knowledge.jsonl").read_text().splitlines()]
    assert report["records"]==2
    assert {r["content_license"] for r in rows}=={"CC BY-SA 4.0"}
    assert all(r["training_approved"] is False for r in rows)
    assert all(r["privacy_status"]=="needs_content_screening" for r in rows)

def test_topics_rotate_between_scheduled_cycles(tmp_path,monkeypatch):
    calls=[]
    def fake(site,endpoint,params):
        calls.append(params.get("q"))
        return {"items":[]}
    monkeypatch.setattr(se,"_api",fake); monkeypatch.setattr(se.time,"sleep",lambda _:None)
    se.collect_stackexchange_text(tmp_path,["a","b","c","d","e","f","g"],max_topics=3,per_topic=1,sites=("math",),start_index=0)
    first=set(calls); calls.clear()
    se.collect_stackexchange_text(tmp_path,["a","b","c","d","e","f","g"],max_topics=3,per_topic=1,sites=("math",),start_index=3)
    second=set(calls)
    assert first=={"a","b","c"}
    assert second=={"d","e","f"}
