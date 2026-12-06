#!/usr/bin/env python3
"""Score text-source usefulness while preserving every source record."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from aurora.intake_guidance import load_guidance,triage_records
from aurora.knowledge_links import load_jsonl

def main()->int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",action="append",required=True,help="JSONL source file; repeat as needed")
 p.add_argument("--guidance",default="configs/knowledge-ocean-intake-guidance.json")
 p.add_argument("--output",default="data/knowledge-ocean/triage/text-intake-triage.json")
 a=p.parse_args()
 records=[]
 for filename in a.input:
  records.extend(load_jsonl(filename))
 result=triage_records(records,load_guidance(a.guidance))
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"output":str(out),**result["summary"]},indent=2))
 return 0
if __name__=="__main__": raise SystemExit(main())
