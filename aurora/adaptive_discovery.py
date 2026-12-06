"""Auditable, bounded query suggestions driven by Knowledge Ocean coverage gaps.

This planner proposes searches; it does not fetch content, verify claims, or
approve training. All suggestions remain within the active text lane.
"""
from __future__ import annotations
import re
from typing import Any

TOKEN_RE=re.compile(r"(?<![a-z0-9])[a-z][a-z-]{3,}(?![a-z0-9])",re.I)
NOISE_TERMS={
 "https","http","www","source","record","wikipedia","wikidata","primary","sources",
 "methods","reference","references","article","articles","journal","study","studies",
 "research","data","dataset","datasets","documentation","explanations","annotations",
 "abstract","background","results","conclusion","conclusions","introduction","copyright",
 "license","licensed","available","online","published","publication","publisher","authors",
 "author","doi","pmid","pmcid","open","access","full","text","metadata","knowledge",
 "title","description","content","retrieved","updated","version","page","pages","external",
 "link","links","category","categories","biology","chemistry","physics","mathematics",
 "science","scientific","general","language","history","geography","medicine","computer",
 "engineering","environmental","health","public","theory","system","systems"
}

def _record_blob(record:dict[str,Any])->str:
    parts=[]
    for key in ("title","label","description","abstract","text","extract","definition","caption","transcript","content_type"):
        value=record.get(key)
        if isinstance(value,str): parts.append(value[:12000])
    for key in ("tags","keywords","aliases"):
        value=record.get(key)
        if isinstance(value,list): parts.extend(str(x) for x in value[:50] if isinstance(x,(str,int,float)))
    return " ".join(parts).lower()

def plan_adaptive_text_queries(records:list[dict[str,Any]],guidance:dict[str,Any],*,max_queries:int=30)->dict[str,Any]:
    if not 1<=max_queries<=100: raise ValueError("max_queries must be between 1 and 100")
    taxonomy=guidance.get("cross_modal_text_topics",{})
    if not isinstance(taxonomy,dict): raise ValueError("Guidance has no cross-modal text taxonomy")
    blobs=[_record_blob(row) for row in records]
    combined=" ".join(blobs)
    suggestions=[]
    for modality,topics in taxonomy.items():
        if not isinstance(topics,list): continue
        topic_hits=[]
        for topic in topics:
            terms=[t for t in TOKEN_RE.findall(str(topic).lower()) if len(t)>2]
            hits=sum(1 for blob in blobs if any(re.search(r"(?<![a-z0-9])"+re.escape(term)+r"(?![a-z0-9])",blob) for term in terms))
            topic_hits.append((hits,str(topic)))
        topic_hits.sort(key=lambda item:(item[0],item[1]))
        # Add the least-covered useful topics first. The whole modality stays a text query.
        for hits,topic in topic_hits:
            if hits==0:
                query=f"{topic} explanations documentation datasets annotations"
                suggestions.append({
                    "query":query,"active_modality":"text","supports_modality":modality,
                    "coverage_hits":hits,"reason":"topic_not_detected_in_current_text_records",
                    "origin":"cross_modal_text_guidance","fetch_authorized":False
                })
    # General discovery gaps: retain rare but meaningful terms found in current corpus.
    term_counts={}
    for blob in blobs:
        for term in set(TOKEN_RE.findall(blob)):
            if term not in NOISE_TERMS and not term.isdigit():
                term_counts[term]=term_counts.get(term,0)+1
    rare_terms=sorted((term for term,count in term_counts.items() if count==1 and len(term)>=6))
    for term in rare_terms:
        if len(suggestions)>=max_queries*4: break
        suggestions.append({
            "query":f"{term} scholarly overview textbook primary source",
            "active_modality":"text","supports_modality":"general_text",
            "coverage_hits":1,"reason":"single_record_topic_may_need_independent_source_discovery",
            "origin":"corpus_coverage_gap","fetch_authorized":False
        })
    unique={}
    for item in suggestions: unique.setdefault(item["query"].lower(),item)
    chosen=list(unique.values())[:max_queries]
    return {
      "schema_version":1,"planner":"bounded_adaptive_text_query_planner",
      "active_modality":"text","records_analysed":len(records),
      "suggested_queries":chosen,
      "summary":{"queries_suggested":len(chosen),"cross_modal_lanes_considered":len(taxonomy),
        "content_fetched":False,"truth_verified":False,"training_approved":False,"training_started":False},
      "limitations":["Coverage is estimated from available text metadata and excerpts.",
        "Absence from this corpus does not mean a topic is unknown globally.",
        "Rare-term suggestions exclude common metadata, citation identifiers and generic corpus vocabulary.",
        "Suggestions are leads only; source allowlists, robots, rights and privacy gates still apply."]
    }
