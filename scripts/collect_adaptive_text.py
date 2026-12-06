#!/usr/bin/env python3
"""Execute adaptive text discovery across active, registry-approved text adapters.

The planner supplies search terms only. Each adapter retains its own source,
rate limits and provenance. No arbitrary URL crawling or binary download.
"""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from aurora.knowledge_ocean_registry import load_registry,validate_source_selection
from aurora.wikipedia_knowledge import collect_wikipedia_knowledge
from aurora.wiktionary_knowledge import collect_wiktionary
from aurora.research_metadata import collect_research_metadata
from aurora.institutional_metadata import collect_institutional_metadata
from aurora.preprint_metadata import collect_arxiv_metadata, collect_europe_pmc_metadata

def main()->int:
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--query-plan",required=True)
 p.add_argument("--registry",default="configs/knowledge-ocean-source-registry.json")
 p.add_argument("--output-dir",default="data/knowledge-ocean/adaptive-text")
 p.add_argument("--max-queries",type=int,default=10)
 p.add_argument("--max-wikipedia-pages",type=int,default=10)
 p.add_argument("--max-wiktionary-entries",type=int,default=20)
 p.add_argument("--max-research-per-provider",type=int,default=5)
 p.add_argument("--max-institutional-per-provider",type=int,default=3)
 p.add_argument("--max-preprint-per-topic",type=int,default=2)
 p.add_argument("--execute",action="store_true")
 a=p.parse_args()
 if not a.execute:p.error("Refusing to fetch: explicit --execute is required.")
 if not 1<=a.max_queries<=20:p.error("max-queries must be between 1 and 20.")
 # Wiktionary's adapter supports up to 200 entries; this bounded discovery
 # pass deliberately allows 40. Other adapters retain their 30-item cap.
 if not 1<=a.max_wiktionary_entries<=40:
  p.error("max-wiktionary-entries must be between 1 and 40.")
 for name,value in (("max-wikipedia-pages",a.max_wikipedia_pages),("max-research-per-provider",a.max_research_per_provider),("max-institutional-per-provider",a.max_institutional_per_provider)):
  if not 1<=value<=30:p.error(f"{name} must be between 1 and 30.")
 registry=load_registry(a.registry)
 validate_source_selection(registry,"text",["wikipedia_en"])
 validate_source_selection(registry,"text",["wiktionary_en"])
 validate_source_selection(registry,"text",["openalex","crossref"])
 validate_source_selection(registry,"text",["nasa_publications","nist_publications","nih_bookshelf"])
 validate_source_selection(registry,"text",["arxiv","europe_pmc"])
 plan=json.loads(Path(a.query_plan).read_text(encoding="utf-8"))
 if plan.get("active_modality")!="text":p.error("Only text-lane query plans are accepted.")
 topics=[]
 for row in plan.get("suggested_queries",[]):
  if isinstance(row,dict) and row.get("active_modality")=="text":
   q=row.get("query")
   if isinstance(q,str) and q.strip() and q.strip() not in topics:topics.append(q.strip())
 topics=topics[:a.max_queries]
 if not topics:
  result={"status":"no_queries","queries_executed":0,"training_approved":False,"training_started":False}
 else:
  root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
  wiki=collect_wikipedia_knowledge(output_dir=root/"wikipedia",topics=topics,max_pages=a.max_wikipedia_pages,results_per_topic=2,pause_seconds=1.0,max_article_chars=30000)
  lexical_terms=[]
  for q in topics:
   words=re.findall(r"[A-Za-z][A-Za-z'-]{2,}",q)
   if words:
    # Prefer topic phrase, bounded for lexical search.
    lexical_terms.append(" ".join(words[:4]))
  lexical_terms=list(dict.fromkeys(lexical_terms))[:a.max_queries]
  wiktionary=collect_wiktionary(root/"wiktionary",lexical_terms,a.max_wiktionary_entries,pause_seconds=.5)
  research=collect_research_metadata(root/"research",topics,a.max_research_per_provider)
  institutional=collect_institutional_metadata(root/"institutional",topics,a.max_institutional_per_provider)
  arxiv=collect_arxiv_metadata(root/"research",topics,a.max_preprint_per_topic)
  europe_pmc=collect_europe_pmc_metadata(root/"research",topics,a.max_preprint_per_topic)
  result={"status":"completed","queries_executed":len(topics),"queries":topics,
   "sources":{"wikipedia":wiki,"wiktionary":wiktionary,"research_metadata":research,"institutional":institutional,"arxiv":arxiv,"europe_pmc":europe_pmc},
   "execution_scope":"Only active text adapters in source registry; metadata-only scholarly discovery; no binary media or arbitrary URLs.",
   "training_approved":False,"training_started":False}
 (Path(a.output_dir)).mkdir(parents=True,exist_ok=True)
 (Path(a.output_dir)/"adaptive-text-collection-report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
 print(json.dumps({k:v for k,v in result.items() if k!="sources"},indent=2))
 return 0
if __name__=="__main__":raise SystemExit(main())
