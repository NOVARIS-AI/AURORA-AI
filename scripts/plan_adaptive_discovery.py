#!/usr/bin/env python3
"""Suggest new text searches from knowledge coverage gaps."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from aurora.adaptive_discovery import plan_adaptive_text_queries
from aurora.intake_guidance import load_guidance
from aurora.knowledge_links import load_jsonl

def main()->int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",action="append",required=True)
 p.add_argument("--guidance",default="configs/knowledge-ocean-intake-guidance.json")
 p.add_argument("--output",default="data/knowledge-ocean/triage/adaptive-query-plan.json")
 p.add_argument("--max-queries",type=int,default=30)
 a=p.parse_args()
 records=[]
 for path in a.input: records.extend(load_jsonl(path))
 result=plan_adaptive_text_queries(records,load_guidance(a.guidance),max_queries=a.max_queries)
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
 print(json.dumps({"output":str(out),**result["summary"]},indent=2))
 return 0
if __name__=="__main__": raise SystemExit(main())
