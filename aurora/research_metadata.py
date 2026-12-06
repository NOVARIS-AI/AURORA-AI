"""Metadata-only discovery of scholarly text through OpenAlex and Crossref."""
from __future__ import annotations
import json,time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request,urlopen

UA="AURORA-KnowledgeOcean/1.0 (metadata discovery; https://github.com/NOVARIS-AI/AURORA-AI)"

def _get(url:str)->dict[str,Any]:
    req=Request(url,headers={"User-Agent":UA,"Accept":"application/json"})
    with urlopen(req,timeout=25) as res: raw=res.read(3_000_001)
    if len(raw)>3_000_000: raise ValueError("Research metadata response exceeded 3 MB cap")
    return json.loads(raw.decode("utf-8"))

def collect_research_metadata(output_dir:str|Path,topics:list[str],max_per_provider:int=20)->dict[str,Any]:
    if not 1<=max_per_provider<=100: raise ValueError("max_per_provider must be between 1 and 100")
    rows=[];errors=[]
    for topic in topics:
        try:
            url="https://api.openalex.org/works?"+urlencode({"search":topic,"per-page":min(max_per_provider,25),"select":"id,doi,title,publication_year,type,authorships,primary_location,open_access,biblio"})
            data=_get(url)
            for item in data.get("results",[]):
                rows.append({"source_id":item.get("id"),"provider":"openalex","title":item.get("title"),"doi":item.get("doi"),"publication_year":item.get("publication_year"),"work_type":item.get("type"),"authors":[(a.get("author") or {}).get("display_name") for a in item.get("authorships",[])[:30]],"landing_url":(item.get("primary_location") or {}).get("landing_page_url"),"open_access":item.get("open_access"),"metadata_only":True,"full_text_fetched":False,"modality":"text","knowledge_status":"bibliographic_metadata_not_claim_verification","training_status":"not_assessed_not_approved"})
        except Exception as exc: errors.append({"provider":"openalex","topic":topic,"error":str(exc)[:500]})
        try:
            url="https://api.crossref.org/works?"+urlencode({"query":topic,"rows":min(max_per_provider,25),"select":"DOI,title,author,published,type,URL"})
            data=_get(url)
            for item in data.get("message",{}).get("items",[]):
                titles=item.get("title") or []
                authors=[(" ".join(filter(None,[a.get("given"),a.get("family")]))) for a in item.get("author",[])[:30]]
                rows.append({"source_id":"https://doi.org/"+item["DOI"] if item.get("DOI") else None,"provider":"crossref","title":titles[0] if titles else None,"doi":item.get("DOI"),"publication_year":(((item.get("published") or {}).get("date-parts") or [[None]])[0][0]),"work_type":item.get("type"),"authors":authors,"landing_url":item.get("URL"),"metadata_only":True,"full_text_fetched":False,"modality":"text","knowledge_status":"publisher_deposited_metadata_not_claim_verification","training_status":"not_assessed_not_approved"})
        except Exception as exc: errors.append({"provider":"crossref","topic":topic,"error":str(exc)[:500]})
        time.sleep(.3)
    # Keep provider-specific records; deduplicate exact provider/source pairs.
    unique={ (r.get("provider"),r.get("source_id")):r for r in rows if r.get("source_id") }
    rows=list(unique.values())
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    path=out/"research-metadata.jsonl"
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    report={"sources":["openalex","crossref"],"modality":"text","metadata_records":len(rows),"errors":errors,"full_text_fetched":False,"training_approved":False,"training_started":False,"output":str(path)}
    (out/"research-metadata-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
