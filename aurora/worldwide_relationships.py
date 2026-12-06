"""Evidence-labelled concept relationship graph for AURORA.

Creates candidate links only from explicit identifiers and structured fields.
It does not infer causal, semantic, cultural, or factual equivalence from prose.
"""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from typing import Any, Iterable

RELATION_FIELDS = {
    "same_subject": ("subject_ids", "subject_id"),
    "same_country": ("country_codes", "country_code"),
    "same_language": ("language_codes", "language_code"),
    "same_region": ("world_regions", "world_region", "region"),
    "same_learning_pathway": ("learning_pathways", "learning_pathway"),
}
IDENTIFIER_FIELDS = ("entity_id", "qid", "doi", "concept_uri", "occupation_uri", "skill_uri")


def _vals(row: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    out=[]
    for key in keys:
        value=row.get(key)
        if isinstance(value,str) and value.strip(): out.append(value.strip())
        elif isinstance(value,list): out.extend(x.strip() for x in value if isinstance(x,str) and x.strip())
    return list(dict.fromkeys(out))


def _node_id(source: str, row: dict[str, Any], index: int) -> str:
    for key in IDENTIFIER_FIELDS:
        value=row.get(key)
        if isinstance(value,str) and value.strip():
            return f"{key}:{value.strip()}"
    raw=json.dumps(row,sort_keys=True,ensure_ascii=False,default=str)
    return f"{source}:{hashlib.sha256(raw.encode()).hexdigest()[:20]}:{index}"


def build_relationship_graph(records: Iterable[dict[str, Any]], source_name: str="knowledge_ocean") -> dict[str, Any]:
    nodes=[]
    index: dict[tuple[str,str],list[str]]={}
    for i,row in enumerate(records):
        if not isinstance(row,dict): continue
        node_id=_node_id(source_name,row,i)
        node={
            "id":node_id,"source":source_name,
            "source_record_id":str(row.get("source_id") or row.get("entity_id") or row.get("id") or ""),
            "title":row.get("title") or row.get("label") or row.get("name") or "",
            "content_sha256":row.get("content_sha256") or row.get("sha256"),
            "training_approved":False,
        }
        nodes.append(node)
        for relation,fields in RELATION_FIELDS.items():
            values=_vals(row,fields)
            for value in values:
                normalized=value.casefold() if relation in {"same_language","same_region","same_learning_pathway"} else value.upper() if relation=="same_country" else value.casefold()
                index.setdefault((relation,normalized),[]).append(node_id)
    edges={}
    for (relation,value),ids in index.items():
        unique=list(dict.fromkeys(ids))
        # Bounded pairwise links prevent quadratic graph explosions.
        if len(unique)<2: continue
        anchor=unique[0]
        for other in unique[1:201]:
            if anchor==other: continue
            key=(anchor,other,relation,value)
            edges[key]={
                "source":anchor,"target":other,"relation":relation,
                "shared_explicit_value":value,
                "evidence":"matching_explicit_structured_metadata",
                "confidence":"candidate_not_semantically_verified",
                "directional":False,
            }
    return {
        "schema_version":1,
        "graph_type":"evidence_labelled_concept_relationship_candidates",
        "nodes":nodes,"edges":list(edges.values()),
        "limits":{
            "prose_semantic_inference":False,
            "causal_inference":False,
            "equivalence_inference":False,
            "community_knowledge_consent_inferred":False,
            "training_approved":False,"training_started":False,
        },
        "summary":{
            "nodes":len(nodes),"candidate_edges":len(edges),
            "relationship_counts":dict(Counter(e["relation"] for e in edges.values())),
            "training_approved":False,
        }
    }


def load_jsonl(paths: Iterable[str]) -> list[dict[str, Any]]:
    rows=[]
    for path in paths:
        with open(path,encoding="utf-8") as stream:
            for n,line in enumerate(stream,1):
                if not line.strip(): continue
                value=json.loads(line)
                if not isinstance(value,dict):
                    raise ValueError(f"{path}:{n}: expected JSON object")
                rows.append(value)
    return rows
