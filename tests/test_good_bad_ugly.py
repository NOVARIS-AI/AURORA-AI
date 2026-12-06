import json
from aurora.good_bad_ugly import route_text_shelves

def test_routes_supported_refuted_and_uncertain_to_separate_shelves_without_text(tmp_path):
 p=tmp_path/"triage.json"
 p.write_text(json.dumps({"records":[
 {"record":{"source_id":"g","content":"secret source body "*20},"triage":{"learning_label":"good","truth_status":"supported"}},
 {"record":{"source_id":"b","content":"counterclaim "*30},"triage":{"learning_label":"bad","truth_status":"refuted"}},
 {"record":{"source_id":"u","content":"uncertain "*30},"triage":{"learning_label":"disputed","truth_status":"disputed"}},
 {"record":{"source_id":"s"},"triage":{"learning_label":"ugly","safety_status":"sensitive"}}]}))
 out=tmp_path/"shelves"; report=route_text_shelves(p,out)
 assert report["shelf_counts"]=={"good":1,"bad":1,"ugly":2}
 assert "secret source body" not in (out/"good.jsonl").read_text()
 assert "refuted_or_contradicted_counterexample" in (out/"bad.jsonl").read_text()
 assert report["training_approved"] is False

def test_duplicate_records_are_indexed_once_and_unknown_is_review_shelf(tmp_path):
 p=tmp_path/"triage.json"; item={"record":{"source_id":"x"},"triage":{"learning_label":"unknown"}}
 p.write_text(json.dumps({"records":[item,item]}))
 report=route_text_shelves(p,tmp_path/"shelves")
 assert report["unique_records_routed"]==1 and report["shelf_counts"]["ugly"]==1
