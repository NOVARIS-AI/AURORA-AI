#!/usr/bin/env python3
"""Suggest new text searches from knowledge coverage gaps."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from aurora.adaptive_discovery import plan_adaptive_text_queries
from aurora.intake_guidance import load_guidance
from aurora.knowledge_links import load_jsonl
from aurora.subject_ontology import load_ontology, coverage_gaps, infer_subject_ids

def main()->int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",action="append",required=True)
 p.add_argument("--guidance",default="configs/knowledge-ocean-intake-guidance.json")
 p.add_argument("--output",default="data/knowledge-ocean/triage/adaptive-query-plan.json")
 p.add_argument("--max-queries",type=int,default=30)
 p.add_argument("--ontology",default="configs/universal-subject-ontology.json")
 a=p.parse_args()
 records=[]
 for path in a.input: records.extend(load_jsonl(path))
 result=plan_adaptive_text_queries(records,load_guidance(a.guidance),max_queries=a.max_queries)
 ontology=load_ontology(a.ontology)
 covered=set()
 for row in records:
  if isinstance(row.get("subject_id"),str): covered.add(row["subject_id"])
  ids=row.get("subject_ids",[])
  if isinstance(ids,list): covered.update(x for x in ids if isinstance(x,str))
  covered.update(item["subject_id"] for item in infer_subject_ids(row,ontology))
 known={row["id"] for row in ontology["subjects"]}
 unknown=sorted(covered-known)
 gaps=coverage_gaps(covered & known,ontology,limit=min(500,a.max_queries*5))
 subject_queries=[{"query":f'{item["label"]} fundamentals textbook explanations curriculum learning resources',
  "active_modality":"text","supports_modality":"education_and_knowledge",
  "subject_id":item["subject_id"],"coverage_hits":0,
  "reason":"subject_branch_has_no_explicit_or_exact_alias_coverage_signal",
  "origin":"universal_subject_ontology","fetch_authorized":False} for item in gaps]
 existing={item["query"].lower() for item in result["suggested_queries"]}
 for item in subject_queries:
  if item["query"].lower() not in existing and len(result["suggested_queries"])<a.max_queries:
   result["suggested_queries"].append(item)
 result["subject_coverage"]={"ontology_id":ontology["ontology_id"],"ontology_version":ontology["version"],
  "subjects_in_ontology":len(ontology["subjects"]),"covered_subject_ids":len(covered),
  "uncovered_subjects_considered":len(gaps),"queries_added":sum(x["origin"]=="universal_subject_ontology" for x in result["suggested_queries"]),
  "unknown_subject_ids_ignored":unknown,"coverage_is_verified":False,"tagging_method":"explicit_ids_plus_exact_alias_label_matches"}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"output":str(out),**result["summary"]},indent=2))
 return 0
if __name__=="__main__": raise SystemExit(main())
