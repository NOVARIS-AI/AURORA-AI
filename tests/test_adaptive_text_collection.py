import json
from pathlib import Path
from unittest.mock import patch
import pytest
from scripts.collect_adaptive_text import main

def test_requires_explicit_execute(monkeypatch,tmp_path):
 plan=tmp_path/"plan.json";plan.write_text(json.dumps({"active_modality":"text","suggested_queries":[]}))
 monkeypatch.setattr("sys.argv",["x","--query-plan",str(plan)])
 with pytest.raises(SystemExit):main()

def test_dispatches_only_text_queries_to_registered_adapters(monkeypatch,tmp_path):
 plan=tmp_path/"plan.json";plan.write_text(json.dumps({"active_modality":"text","suggested_queries":[
  {"active_modality":"text","query":"acoustics explanations documentation"},
  {"active_modality":"image","query":"image download"}]}))
 monkeypatch.setattr("sys.argv",["x","--query-plan",str(plan),"--output-dir",str(tmp_path/"out"),"--max-wiktionary-entries","40","--execute"])
 with patch("scripts.collect_adaptive_text.load_registry",return_value={}),patch("scripts.collect_adaptive_text.validate_source_selection"),patch("scripts.collect_adaptive_text.collect_wikipedia_knowledge",return_value={"pages_stored":1}) as wiki,patch("scripts.collect_adaptive_text.collect_wiktionary",return_value={"entries_collected":1}) as lex,patch("scripts.collect_adaptive_text.collect_research_metadata",return_value={"metadata_records":2}) as research,patch("scripts.collect_adaptive_text.collect_institutional_metadata",return_value={"metadata_records":3}) as institutional,patch("scripts.collect_adaptive_text.collect_arxiv_metadata",return_value={"metadata_records":4}) as arxiv,patch("scripts.collect_adaptive_text.collect_europe_pmc_metadata",return_value={"metadata_records":5}) as europe_pmc:
  assert main()==0
  assert wiki.call_args.kwargs["topics"]==["acoustics explanations documentation"]
  assert lex.call_args.args[1]==["acoustics explanations documentation"]
  assert lex.call_args.args[2]==40
  assert research.call_args.args[1]==["acoustics explanations documentation"]
  assert institutional.call_args.args[1]==["acoustics explanations documentation"]
  assert arxiv.call_args.args[1]==["acoustics explanations documentation"]
  assert europe_pmc.call_args.args[1]==["acoustics explanations documentation"]
  report=json.loads((tmp_path/"out"/"adaptive-text-collection-report.json").read_text())
  assert report["training_approved"] is False and report["training_started"] is False

def test_rejects_wiktionary_limit_above_safe_workflow_cap(monkeypatch,tmp_path):
 plan=tmp_path/"plan.json";plan.write_text(json.dumps({"active_modality":"text","suggested_queries":[]}))
 monkeypatch.setattr("sys.argv",["x","--query-plan",str(plan),"--max-wiktionary-entries","41","--execute"])
 with pytest.raises(SystemExit):
  main()
