import json
from aurora.intake_guidance import load_guidance,score_text_record,triage_records

def test_useful_cross_modal_text_gets_priority_but_not_truth_or_training_approval(tmp_path):
 p=tmp_path/"g.json";p.write_text(json.dumps({"mode":"discover_score_preserve","active_modality":"text",
 "priority_signals":{"source_has_revision_or_publication_identity":2,"source_has_author_or_institution":2,"source_has_references_or_citations":2,"source_has_method_or_evidence_detail":2,"source_has_stable_identifiers":1,"source_has_relevant_cross_modal_metadata":2,"source_is_primary_or_official_for_its_claim_scope":2}}))
 g=load_guidance(p)
 row={"source_id":"paper:1","publication_year":2025,"authors":["A"],"citations":["doi"],"methods":"method","caption":"diagram caption","official_source":True}
 result=score_text_record(row,g)
 assert result["intake_priority"]=="high"
 assert result["preserve_record"] is True
 assert result["truth_status"]=="unverified"
 assert result["training_approved"] is False

def test_low_priority_is_preserved_not_discarded(tmp_path):
 p=tmp_path/"g.json";p.write_text(json.dumps({"mode":"discover_score_preserve","active_modality":"text","priority_signals":{}}))
 result=triage_records([{"source_id":"unknown","text":"useful maybe"}],load_guidance(p))
 assert result["summary"]["preserved"]==1
 assert result["records"][0]["triage"]["intake_priority"]=="low"
 assert result["summary"]["training_started"] is False


def test_good_bad_ugly_and_disputed_labels_preserve_records_without_auto_training():
 from aurora.intake_guidance import classify_learning_record
 cases = [
  ({"evidence_status":"supported"}, "good"),
  ({"evidence_status":"refuted"}, "bad"),
  ({"evidence_status":"disputed"}, "disputed"),
  ({"quality_status":"spam"}, "ugly"),
  ({}, "unknown"),
 ]
 for record, expected in cases:
  result = classify_learning_record(record, evidence_status=record.get("evidence_status","unknown"), quality_status=record.get("quality_status","unknown"))
  assert result["learning_label"] == expected
  assert result["preserve_record"] is True
  assert result["training_eligible"] is False
