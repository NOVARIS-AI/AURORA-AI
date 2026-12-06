"""Bounded Stack Exchange Q&A intake with per-post licence and provenance metadata."""
from __future__ import annotations
import hashlib, html, json, re, time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

UA = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
SITES = ("stackoverflow", "math", "physics", "biology", "chemistry", "stats", "askubuntu")

class _Text(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts=[]; self.skip=0
    def handle_starttag(self, tag, attrs):
        if tag in {"script","style"}: self.skip += 1
        if tag in {"p","br","li","div","pre","blockquote"}: self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in {"script","style"} and self.skip: self.skip -= 1
        if tag in {"p","li","pre","blockquote"}: self.parts.append("\n")
    def handle_data(self, data):
        if not self.skip: self.parts.append(data)
    def text(self):
        return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", html.unescape("".join(self.parts)))).strip()

def _plain(value: str, limit: int) -> str:
    parser=_Text(); parser.feed(value or "")
    return parser.text()[:limit]

def _api(site: str, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
    query=urlencode({**params,"site":site})
    req=Request(f"https://api.stackexchange.com/2.3/{endpoint}?{query}", headers={"User-Agent":UA,"Accept":"application/json"})
    with urlopen(req, timeout=25) as response: raw=response.read(2_000_001)
    if len(raw)>2_000_000: raise ValueError("Stack Exchange response exceeded 2 MB cap")
    payload=json.loads(raw.decode("utf-8"))
    if not isinstance(payload,dict): raise ValueError("Unexpected Stack Exchange API response")
    if payload.get("backoff"): time.sleep(min(10,int(payload["backoff"])))
    return payload

def collect_stackexchange_text(output_dir: str|Path, topics: list[str], *, max_topics: int=5, per_topic: int=3, sites: tuple[str,...]=SITES, start_index: int=0) -> dict[str,Any]:
    if not 1<=max_topics<=8 or not 1<=per_topic<=5: raise ValueError("max_topics must be 1..8 and per_topic 1..5")
    available=[t.strip() for t in topics if isinstance(t,str) and t.strip()]
    if not available: available=["biology","chemistry","physics","mathematics","computer science"]
    offset=start_index % len(available)
    rotated=available[offset:]+available[:offset]
    selected=rotated[:max_topics]
    rows=[]; errors=[]; answer_ids={site:set() for site in sites}; questions={}
    for site in sites:
        for topic in selected:
            try:
                data=_api(site,"search/advanced",{"q":topic,"pagesize":per_topic,"page":1,"order":"desc","sort":"relevance","filter":"withbody"})
                for item in data.get("items",[]):
                    post_id=item.get("question_id") or item.get("post_id"); body=item.get("body")
                    if not isinstance(post_id,int) or not isinstance(body,str) or not body.strip(): continue
                    plain=_plain(body,16000)
                    if len(plain)<40: continue
                    url=item.get("link") or f"https://{site}.stackexchange.com/questions/{post_id}"
                    row={"schema_version":1,"provider":"stackexchange","source":"Stack Exchange","source_id":f"stackexchange:{site}:question:{post_id}","post_id":post_id,"site":site,"title":item.get("title",""),"source_url":url,"content":plain,"content_sha256":hashlib.sha256(plain.encode()).hexdigest(),"content_license":item.get("content_license"),"license_url":"https://stackoverflow.com/help/licensing","score":item.get("score",0),"answer_count":item.get("answer_count",0),"accepted_answer_id":item.get("accepted_answer_id"),"creation_date":item.get("creation_date"),"last_activity_date":item.get("last_activity_date"),"metadata_only":False,"full_text_fetched":True,"modality":"text","rights_status":"license_label_captured_requires_scope_and_obligation_review","privacy_status":"needs_content_screening","possible_personal_data":True,"truth_status":"unverified","quality_status":"unknown","safety_status":"unknown","training_status":"not_assessed_not_approved","training_approved":False}
                    rows.append(row); questions[(site,post_id)]=row
                    aid=item.get("accepted_answer_id")
                    if isinstance(aid,int): answer_ids[site].add(aid)
            except Exception as exc: errors.append({"site":site,"topic":topic,"error":str(exc)[:300]})
            time.sleep(0.25)
    for site, ids in answer_ids.items():
        if not ids: continue
        try:
            id_text=";".join(str(x) for x in sorted(ids)[:100])
            data=_api(site,f"answers/{id_text}",{"filter":"withbody","pagesize":100})
            for item in data.get("items",[]):
                aid=item.get("answer_id"); body=item.get("body"); qid=item.get("question_id")
                if not isinstance(aid,int) or not isinstance(body,str): continue
                plain=_plain(body,16000)
                if len(plain)<40: continue
                q=questions.get((site,qid),{})
                url=item.get("link") or f"https://{site}.stackexchange.com/a/{aid}"
                rows.append({"schema_version":1,"provider":"stackexchange","source":"Stack Exchange","source_id":f"stackexchange:{site}:answer:{aid}","post_id":aid,"question_id":qid,"site":site,"title":f"Accepted answer: {q.get('title','')}","source_url":url,"parent_question_id":qid,"content":plain,"content_sha256":hashlib.sha256(plain.encode()).hexdigest(),"content_license":item.get("content_license"),"license_url":"https://stackoverflow.com/help/licensing","score":item.get("score",0),"is_accepted_answer":True,"metadata_only":False,"full_text_fetched":True,"modality":"text","rights_status":"license_label_captured_requires_scope_and_obligation_review","privacy_status":"needs_content_screening","possible_personal_data":True,"truth_status":"unverified","quality_status":"unknown","safety_status":"unknown","training_status":"not_assessed_not_approved","training_approved":False})
        except Exception as exc: errors.append({"site":site,"topic":"accepted_answers","error":str(exc)[:300]})
        time.sleep(0.5)
    rows=list({(r["provider"],r["source_id"]):r for r in rows}.values())
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    path=out/"stackexchange-knowledge.jsonl"
    path.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows),encoding="utf-8")
    report={"provider":"stackexchange","sites":list(sites),"topics":selected,"records":len(rows),"questions":sum(":question:" in r["source_id"] for r in rows),"accepted_answers":sum(":answer:" in r["source_id"] for r in rows),"errors":errors,"full_text_fetched":True,"training_approved":False,"note":"Per-post licence labels are preserved; public visibility and CC BY-SA do not automatically establish suitability for every training use. Privacy and safety screening remain pending."}
    (out/"stackexchange-intake-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
