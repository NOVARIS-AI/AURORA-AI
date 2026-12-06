"""Bounded text-only Wiktionary collection through the official MediaWiki API."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API="https://en.wiktionary.org/w/api.php"
USER_AGENT="AURORA-KnowledgeOcean/1.0 (public research; contact via repository)"
DEFAULT_TERMS=["science","biology","chemistry","physics","mathematics","algorithm","energy","cell","evolution","gravity","language","knowledge","Nigeria"]

def _api(params: dict[str, Any], timeout: int=20) -> dict[str, Any]:
    query=urlencode({"format":"json","formatversion":2,"maxlag":5,**params})
    req=Request(f"{API}?{query}",headers={"User-Agent":USER_AGENT,"Accept":"application/json"})
    for attempt in range(5):
        try:
            with urlopen(req, timeout=timeout) as response:
                raw = response.read(2_000_001)
            break
        except HTTPError as exc:
            if exc.code != 429 or attempt == 4:
                raise
            retry_after = exc.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else min(60.0, 2.0 ** (attempt + 1))
            except (TypeError, ValueError):
                delay = min(60.0, 2.0 ** (attempt + 1))
            time.sleep(max(1.0, min(delay, 90.0)))
    if len(raw)>2_000_000: raise ValueError("Wiktionary API response exceeded 2 MB cap")
    data=json.loads(raw.decode("utf-8"))
    if "error" in data: raise RuntimeError(f"Wiktionary API error: {data['error']}")
    return data

def collect_wiktionary(output_dir: str|Path, terms: list[str]|None=None, max_entries: int=40, pause_seconds: float=.5) -> dict[str,Any]:
    if not 1<=max_entries<=200: raise ValueError("max_entries must be between 1 and 200")
    if pause_seconds<.2: raise ValueError("pause_seconds must be at least 0.2")
    terms=terms or DEFAULT_TERMS
    rows=[]; errors=[]; seen=set()
    for term_index, term in enumerate(terms):
        if len(rows)>=max_entries: break
        if term_index:
            time.sleep(max(1.0, pause_seconds))
        try:
            search=_api({"action":"query","list":"search","srsearch":term,"srnamespace":0,"srlimit":5})
            for hit in search.get("query",{}).get("search",[]):
                if len(rows)>=max_entries: break
                title=hit.get("title")
                if not title or title in seen: continue
                seen.add(title)
                time.sleep(pause_seconds)
                page=_api({"action":"query","prop":"extracts|info|revisions","explaintext":1,"exsectionformat":"plain","inprop":"url","rvprop":"ids|timestamp","rvslots":"main","titles":title})
                pages=page.get("query",{}).get("pages",[])
                if not pages: continue
                p=pages[0]; extract=str(p.get("extract") or "").strip()
                if not extract: continue
                extract=extract[:40000]
                revision=(p.get("revisions") or [{}])[0]
                record={"source":"Wiktionary","provider":"wiktionary_en","source_id":f"wiktionary:{p.get('pageid',title)}","title":title,"source_url":p.get("fullurl") or f"https://en.wiktionary.org/wiki/{title.replace(' ','_')}","page_id":p.get("pageid"),"revision_id":revision.get("revid"),"revision_timestamp":revision.get("timestamp"),"definition_text":extract,"content_sha256":hashlib.sha256(extract.encode()).hexdigest(),"source_license":"CC BY-SA 4.0 / GFDL (verify page-specific/imported notices)","attribution_required":True,"knowledge_status":"source_attributed_pending_independent_claim_verification","training_status":"not_assessed_not_approved","training_approved":False,"modality":"text","retrieved_at":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
                rows.append(record)
        except Exception as exc:
            errors.append({"term":term,"error":str(exc)[:500]})
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    data_path=out/"wiktionary-knowledge.jsonl"
    data_path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    report={"source":"wiktionary_en","modality":"text","terms_requested":len(terms),"entries_collected":len(rows),"errors":errors,"training_approved":False,"training_started":False,"binary_assets_downloaded":False,"output":str(data_path)}
    (out/"wiktionary-intake-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
