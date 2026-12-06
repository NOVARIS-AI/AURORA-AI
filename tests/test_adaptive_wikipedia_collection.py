import json
from pathlib import Path
from unittest.mock import patch
import pytest
from scripts.collect_adaptive_wikipedia import main

def test_requires_explicit_execution(monkeypatch,tmp_path):
 plan=tmp_path/"plan.json";plan.write_text(json.dumps({"active_modality":"text","suggested_queries":[{"active_modality":"text","query":"phonetics explanation"}]}))
 monkeypatch.setattr("sys.argv",["x","--query-plan",str(plan)])
 with pytest.raises(SystemExit):
  main()

def test_only_text_queries_sent_to_wikipedia_adapter(monkeypatch,tmp_path):
 plan=tmp_path/"plan.json";plan.write_text(json.dumps({"active_modality":"text","suggested_queries":[
  {"active_modality":"text","query":"phonetics explanations"},
  {"active_modality":"image","query":"download image"},
  {"active_modality":"text","query":"acoustics documentation"}]}))
 monkeypatch.setattr("sys.argv",["x","--query-plan",str(plan),"--output-dir",str(tmp_path/"out"),"--execute"])
 fake={"pages_stored":2,"training_approved":False,"training_started":False}
 with patch("scripts.collect_adaptive_wikipedia.validate_source_selection"),patch("scripts.collect_adaptive_wikipedia.load_registry",return_value={}),patch("scripts.collect_adaptive_wikipedia.collect_wikipedia_knowledge",return_value=fake) as collect:
  assert main()==0
  assert collect.call_args.kwargs["topics"]==["phonetics explanations","acoustics documentation"]
  assert collect.call_args.kwargs["max_pages"]==10
