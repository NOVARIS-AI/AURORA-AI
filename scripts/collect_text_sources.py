#!/usr/bin/env python3
"""Collect Wiktionary definitions and metadata-only scholarly discovery records."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from aurora.knowledge_ocean_registry import load_registry,validate_source_selection
from aurora.wiktionary_knowledge import collect_wiktionary,DEFAULT_TERMS
from aurora.research_metadata import collect_research_metadata
from aurora.institutional_metadata import collect_institutional_metadata
from aurora.preprint_metadata import collect_arxiv_metadata, collect_europe_pmc_metadata
from aurora.stackexchange_knowledge import collect_stackexchange_text
from aurora.open_docs_knowledge import collect_open_docs

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",default="configs/knowledge-ocean-source-registry.json")
    p.add_argument("--output-dir",default="data/knowledge-ocean/additional-text")
    p.add_argument("--terms",default=",".join(DEFAULT_TERMS))
    p.add_argument("--max-wiktionary-entries",type=int,default=40)
    p.add_argument("--max-research-per-provider",type=int,default=10)
    p.add_argument("--max-institutional-per-provider",type=int,default=5)
    p.add_argument("--max-preprint-per-topic",type=int,default=5)
    a=p.parse_args()
    registry=load_registry(a.registry)
    validate_source_selection(registry,"text",["wiktionary_en"])
    validate_source_selection(registry,"text",["openalex","crossref"])
    validate_source_selection(registry,"text",["nasa_publications","nist_publications","nih_bookshelf"])
    validate_source_selection(registry,"text",["arxiv","europe_pmc"])
    validate_source_selection(registry,"text",["stackexchange"])
    validate_source_selection(registry,"text",["github_open_docs"])
    root=Path(a.output_dir)
    reports=[
      collect_wiktionary(root/"wiktionary",[x.strip() for x in a.terms.split(",") if x.strip()],a.max_wiktionary_entries),
      collect_research_metadata(root/"research",[x.strip() for x in a.terms.split(",") if x.strip()],a.max_research_per_provider),
      collect_institutional_metadata(root/"institutional",[x.strip() for x in a.terms.split(",") if x.strip()],a.max_institutional_per_provider),
      collect_arxiv_metadata(root/"research",[x.strip() for x in a.terms.split(",") if x.strip()],a.max_preprint_per_topic),
      collect_europe_pmc_metadata(root/"research",[x.strip() for x in a.terms.split(",") if x.strip()],a.max_preprint_per_topic),
      collect_stackexchange_text(root/"community",[x.strip() for x in a.terms.split(",") if x.strip()],max_topics=5,per_topic=3,start_index=int(os.environ.get("GITHUB_RUN_NUMBER","0"))*5),
      collect_open_docs(root/"open-docs",per_repository=12,start_index=int(os.environ.get("GITHUB_RUN_NUMBER","0"))*12)
    ]
    print(json.dumps({"reports":reports,"training_started":False},indent=2))
    return 0
if __name__=="__main__": raise SystemExit(main())
