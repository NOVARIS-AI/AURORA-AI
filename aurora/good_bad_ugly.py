"""Route preserved text intake records into auditable Good/Bad/Ugly shelves."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any

def _shelf_for(t: dict[str, Any]) -> tuple[str, str]:
    label=t.get("learning_label","unknown"); evidence=t.get("truth_status","unverified")
    quality=t.get("quality_status","unknown"); safety=t.get("safety_status","unknown")
    if safety in {"sensitive","unsafe","malware"} or quality in {"low_quality","spam","misleading"}:
        return "ugly","quality_or_safety_review_required"
    if label=="good" and evidence=="supported": return "good","supported_evidence_candidate"
    if label=="bad" and evidence=="refuted": return "bad","refuted_or_contradicted_counterexample"
    return "ugly","insufficient_or_conflicting_evidence_review_required"

def _reference(r: dict[str,Any], t: dict[str,Any], shelf: str, reason: str) -> dict[str,Any]:
    body=r.get("content") or r.get("definition_text") or r.get("extract") or ""
    digest=r.get("content_sha256") or r.get("sha256")
    if not isinstance(digest,str) or not digest:
        digest=hashlib.sha256(body.encode("utf-8")).hexdigest() if isinstance(body,str) and body else None
    return {
      "source_id":str(r.get("source_id") or r.get("page_id") or r.get("id") or "unknown"),
      "source":r.get("source") or r.get("provider"),"title":r.get("title") or r.get("label"),
      "source_url":r.get("article_url") or r.get("source_url") or r.get("landing_url") or r.get("entity_url"),
      "content_sha256":digest,"shelf":shelf,"shelf_reason":reason,
      "learning_label":t.get("learning_label","unknown"),"learning_label_meaning":t.get("learning_label_meaning"),
      "truth_status":t.get("truth_status","unverified"),"quality_status":t.get("quality_status","unknown"),
      "safety_status":t.get("safety_status","unknown"),"priority":t.get("intake_priority","low"),
      "priority_score":t.get("priority_score",0),"caution_flags":t.get("caution_flags",[]),
      "preserved":True,"training_eligible":False,"training_approved":False,
      "rights_status":r.get("rights_status") or r.get("reuse_status") or "not_assessed",
      "privacy_status":r.get("privacy_status") or "not_assessed"
    }

def route_text_shelves(triage_path: str|Path, output_dir: str|Path) -> dict[str,Any]:
    payload=json.loads(Path(triage_path).read_text(encoding="utf-8")); rows=payload.get("records")
    if not isinstance(rows,list): raise ValueError("Triage input must contain a records list")
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    buckets={k:[] for k in ("good","bad","ugly")}; seen=set()
    for item in rows:
        if not isinstance(item,dict) or not isinstance(item.get("record"),dict) or not isinstance(item.get("triage"),dict): continue
        r,t=item["record"],item["triage"]; shelf,reason=_shelf_for(t); ref=_reference(r,t,shelf,reason)
        identity=(ref["source_id"],ref["content_sha256"])
        if identity in seen: continue
        seen.add(identity); buckets[shelf].append(ref)
    counts={}
    for shelf,entries in buckets.items():
        with (out/f"{shelf}.jsonl").open("w",encoding="utf-8") as f:
            for entry in entries: f.write(json.dumps(entry,ensure_ascii=False,sort_keys=True)+"\n")
        counts[shelf]=len(entries)
    report={"schema_version":1,"pipeline":"AURORA_GOOD_BAD_UGLY_ROUTER_V1","records_received":len(rows),
      "unique_records_routed":sum(counts.values()),"shelf_counts":counts,
      "shelf_meanings":{"good":"supported evidence candidates; not automatically training-cleared",
      "bad":"refuted/contradicted claims retained as counterexamples, not established facts",
      "ugly":"uncertain, disputed, low-quality, misleading or safety-flagged references awaiting review"},
      "preserve_first":True,"raw_text_copied_to_shelves":False,"training_approved":False,
      "training_started":False,"weights_changed":False}
    (out/"shelf-report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return report
