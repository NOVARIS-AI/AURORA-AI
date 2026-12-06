#!/usr/bin/env python3
"""Execute bounded query-plan leads against the approved Wikipedia text adapter.

The query plan cannot supply URLs or change source hosts. This adapter accepts
only generated text queries and enforces a small page/query ceiling.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from aurora.knowledge_ocean_registry import load_registry,validate_source_selection
from aurora.wikipedia_knowledge import collect_wikipedia_knowledge

def main()->int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--query-plan",required=True)
 p.add_argument("--registry",default="configs/knowledge-ocean-source-registry.json")
 p.add_argument("--output-dir",default="data/knowledge-ocean/adaptive-wikipedia")
 p.add_argument("--max-queries",type=int,default=10)
 p.add_argument("--max-pages",type=int,default=10)
 p.add_argument("--pause-seconds",type=float,default=1.0)
 p.add_argument("--execute",action="store_true",help="Explicitly authorise this bounded Wikipedia-only query pass.")
 a=p.parse_args()
 if not a.execute: p.error("Refusing to fetch: pass --execute from the reviewed workflow.")
 if not 1<=a.max_queries<=20 or not 1<=a.max_pages<=20: p.error("max-queries and max-pages must be between 1 and 20.")
 validate_source_selection(load_registry(a.registry),"text",["wikipedia_en"])
 plan=json.loads(Path(a.query_plan).read_text(encoding="utf-8"))
 if plan.get("active_modality")!="text": p.error("Only text-lane query plans are accepted.")
 rows=plan.get("suggested_queries",[])
 topics=[]
 for row in rows:
  if not isinstance(row,dict) or row.get("active_modality")!="text": continue
  query=row.get("query")
  if isinstance(query,str) and query.strip() and query not in topics: topics.append(query.strip())
 topics=topics[:a.max_queries]
 if not topics:
  print(json.dumps({"status":"no_queries","pages_stored":0,"training_approved":False,"training_started":False}))
  return 0
 report=collect_wikipedia_knowledge(output_dir=a.output_dir,topics=topics,max_pages=a.max_pages,
    results_per_topic=2,pause_seconds=max(1.0,a.pause_seconds),max_article_chars=30000)
 report["adaptive_query_plan"]=str(Path(a.query_plan))
 report["adaptive_queries_executed"]=len(topics)
 report["execution_scope"]="Wikipedia API only; generated text queries; no arbitrary URLs"
 report["training_approved"]=False
 report["training_started"]=False
 out_dir=Path(a.output_dir); out_dir.mkdir(parents=True,exist_ok=True)
 (out_dir/"adaptive-collection-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
 print(json.dumps({"status":"completed","queries_executed":len(topics),"pages_stored":report["pages_stored"],"training_approved":False,"training_started":False},indent=2))
 return 0
if __name__=="__main__": raise SystemExit(main())
