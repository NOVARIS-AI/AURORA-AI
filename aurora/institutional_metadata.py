"""Metadata-first institutional science discovery adapters.

NASA NTRS, NIST publication search and NCBI Bookshelf are queried only at
their official domains. This module stores catalogue metadata, not full text.
"""
from __future__ import annotations
import json,time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode,urljoin,urlparse
from urllib.request import Request,urlopen

UA="AURORA-KnowledgeOcean/1.0 (bounded public metadata discovery; https://github.com/NOVARIS-AI/AURORA-AI)"
MAX_BYTES=3_000_000

def _request(url:str,accept:str="application/json")->bytes:
    host=urlparse(url).hostname or ""
    allowed={"ntrs.nasa.gov","www.nist.gov","eutils.ncbi.nlm.nih.gov","www.ncbi.nlm.nih.gov"}
    if host not in allowed: raise ValueError("Institutional adapter blocked a non-allowlisted host")
    req=Request(url,headers={"User-Agent":UA,"Accept":accept})
    with urlopen(req,timeout=25) as response: raw=response.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES: raise ValueError("Institutional response exceeded 3 MB cap")
    return raw

def _json(url:str)->dict[str,Any]:
    return json.loads(_request(url).decode("utf-8"))

class _Links(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.current=None
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            d=dict(attrs);href=d.get("href","")
            if href:self.current={"href":href,"text":""}
    def handle_data(self,data):
        if self.current:self.current["text"]+=data
    def handle_endtag(self,tag):
        if tag=="a" and self.current:
            self.links.append(self.current);self.current=None

def _nasa(topics:list[str],limit:int)->tuple[list[dict],list[dict]]:
    rows=[];errors=[]
    for topic in topics:
        try:
            url="https://ntrs.nasa.gov/api/citations/search?"+urlencode({"query":topic,"page":1,"pageSize":limit})
            data=_json(url)
            docs=data.get("results") or data.get("docs") or []
            for item in docs[:limit]:
                cid=item.get("id") or item.get("citationId") or item.get("identifier")
                if not cid:continue
                rows.append({"source_id":f"nasa-ntrs:{cid}","provider":"nasa_ntrs","title":item.get("title"),"authors":item.get("authors") or item.get("authorNames") or [],"publication_date":item.get("publicationDate") or item.get("publicationYear"),"document_type":item.get("documentType"),"landing_url":f"https://ntrs.nasa.gov/citations/{cid}","metadata_only":True,"full_text_fetched":False,"item_rights_notice":"not_assessed","modality":"text","knowledge_status":"institutional_catalogue_metadata_not_claim_verification","training_status":"not_assessed_not_approved"})
        except Exception as exc:errors.append({"provider":"nasa_ntrs","topic":topic,"error":str(exc)[:300]})
        time.sleep(.25)
    return rows,errors

def _nist(topics:list[str],limit:int)->tuple[list[dict],list[dict]]:
    rows=[];errors=[]
    for topic in topics:
        try:
            url="https://www.nist.gov/publications?"+urlencode({"search_api_fulltext":topic})
            html=_request(url,"text/html").decode("utf-8","replace")
            parser=_Links();parser.feed(html)
            seen=set()
            for link in parser.links:
                href=urljoin("https://www.nist.gov",link["href"])
                parsed=urlparse(href)
                if parsed.hostname not in {"nist.gov","www.nist.gov"}:continue
                if "/publications/" not in parsed.path:continue
                title=" ".join(link["text"].split())
                if not title or href in seen:continue
                seen.add(href)
                rows.append({"source_id":href,"provider":"nist_publications","title":title,"landing_url":href,"search_topic":topic,"metadata_only":True,"full_text_fetched":False,"item_rights_notice":"must_check_item_page_and_embedded_material_not_assessed","modality":"text","knowledge_status":"institutional_catalogue_metadata_not_claim_verification","training_status":"not_assessed_not_approved"})
                if len([r for r in rows if r.get("search_topic")==topic])>=limit:break
        except Exception as exc:errors.append({"provider":"nist_publications","topic":topic,"error":str(exc)[:300]})
        time.sleep(.25)
    return rows,errors

def _nih(topics:list[str],limit:int)->tuple[list[dict],list[dict]]:
    rows=[];errors=[]
    base="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    for topic in topics:
        try:
            search=_json(base+"esearch.fcgi?"+urlencode({"db":"books","term":topic,"retmode":"json","retmax":limit}))
            ids=search.get("esearchresult",{}).get("idlist",[])
            if ids:
                summary=_json(base+"esummary.fcgi?"+urlencode({"db":"books","id":",".join(ids),"retmode":"json"}))
                result=summary.get("result",{})
                for uid in ids:
                    item=result.get(uid,{})
                    bid=item.get("bookid") or uid
                    rows.append({"source_id":f"nih-bookshelf:{bid}","provider":"nih_bookshelf","title":item.get("title"),"authors":[a.get("name") for a in item.get("authors",[])[:30]],"publication_date":item.get("pubdate"),"publisher":item.get("publisher"),"landing_url":f"https://www.ncbi.nlm.nih.gov/books/{bid}/","metadata_only":True,"full_text_fetched":False,"item_rights_notice":"must_check_book_front_matter_and_copyright_not_assessed","modality":"text","knowledge_status":"institutional_catalogue_metadata_not_claim_verification","training_status":"not_assessed_not_approved"})
        except Exception as exc:errors.append({"provider":"nih_bookshelf","topic":topic,"error":str(exc)[:300]})
        time.sleep(.34)
    return rows,errors

def collect_institutional_metadata(output_dir:str|Path,topics:list[str],max_per_provider:int=5)->dict[str,Any]:
    if not 1<=max_per_provider<=20:raise ValueError("max_per_provider must be between 1 and 20")
    topics=[str(t).strip() for t in topics if str(t).strip()][:30]
    rows=[];errors=[]
    for fn in (_nasa,_nist,_nih):
        got,failed=fn(topics,max_per_provider);rows.extend(got);errors.extend(failed)
    unique={(r["provider"],r["source_id"]):r for r in rows}
    rows=list(unique.values())
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    path=out/"institutional-metadata.jsonl"
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    report={"sources":["nasa_publications","nist_publications","nih_bookshelf"],"topics_requested":len(topics),"metadata_records":len(rows),"errors":errors,"full_text_fetched":False,"training_approved":False,"training_started":False,"output":str(path),"rights_note":"Catalogue discovery only; item-level rights, embedded third-party content and privacy are not assessed."}
    (out/"institutional-metadata-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
