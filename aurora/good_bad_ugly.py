"""Route preserved text intake records into auditable Good/Bad/Ugly shelves."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
from typing import Any

PRIVACY_PATTERNS = (
    re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)

def _shelf_for(t: dict[str, Any]) -> tuple[str, str]:
    label=t.get("learning_label","unknown"); evidence=t.get("truth_status","unverified")
    quality=t.get("quality_status","unknown"); safety=t.get("safety_status","unknown")
    if safety in {"sensitive","unsafe","malware"} or t.get("privacy_flagged") or quality in {"low_quality","spam","misleading"}:
        return "ugly","quality_or_safety_review_required"
    if label=="good" and evidence=="supported": return "good","supported_evidence_candidate"
    if label=="bad" and evidence=="refuted": return "bad","refuted_or_contradicted_counterexample"
    return "ugly","insufficient_or_conflicting_evidence_review_required"

def _reference(r: dict[str,Any], t: dict[str,Any], shelf: str, reason: str) -> dict[str,Any]:
    body=r.get("content") or r.get("definition_text") or r.get("extract") or ""
    privacy_flagged=bool(isinstance(body,str) and any(pattern.search(body) for pattern in PRIVACY_PATTERNS)) or t.get("privacy_flagged") is True
    digest=r.get("content_sha256") or r.get("sha256")
    if not isinstance(digest,str) or not digest:
        digest=hashlib.sha256(body.encode("utf-8")).hexdigest() if isinstance(body,str) and body else None
    original_id=str(r.get("source_id") or r.get("page_id") or r.get("id") or "unknown")
    return {
      "source_id":("restricted:"+hashlib.sha256(original_id.encode()).hexdigest()[:20]) if privacy_flagged else original_id,
      "source":None if privacy_flagged else (r.get("source") or r.get("provider")),"title":None if privacy_flagged else (r.get("title") or r.get("label")),
      "source_url":None if privacy_flagged else (r.get("article_url") or r.get("source_url") or r.get("landing_url") or r.get("entity_url")),
      "content_sha256":digest,"shelf":shelf,"shelf_reason":reason,
      "learning_label":t.get("learning_label","unknown"),"learning_label_meaning":t.get("learning_label_meaning"),
      "truth_status":t.get("truth_status","unverified"),"quality_status":t.get("quality_status","unknown"),
      "safety_status":t.get("safety_status","unknown"),"priority":t.get("intake_priority","low"),
      "priority_score":t.get("priority_score",0),"caution_flags":t.get("caution_flags",[]),
      "preserved":True,"training_eligible":False,"training_approved":False,
      "rights_status":r.get("rights_status") or r.get("reuse_status") or "not_assessed",
      "privacy_status":"restricted_quarantine_reference" if privacy_flagged else (r.get("privacy_status") or "not_assessed")
    }

def route_text_shelves(triage_path: str|Path, output_dir: str|Path) -> dict[str,Any]:
    payload=json.loads(Path(triage_path).read_text(encoding="utf-8")); rows=payload.get("records")
    if not isinstance(rows,list): raise ValueError("Triage input must contain a records list")
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    buckets={k:[] for k in ("good","bad","ugly")}; seen={}
    # Merge incremental shelves written after earlier collector stages in this run.
    for shelf in buckets:
        existing=out/f"{shelf}.jsonl"
        if existing.is_file():
            for line in existing.read_text(encoding="utf-8").splitlines():
                try: old=json.loads(line)
                except json.JSONDecodeError: continue
                if isinstance(old,dict):
                    identity=(str(old.get("source_id","unknown")),old.get("content_sha256"))
                    if identity not in seen: seen[identity]=shelf; buckets[shelf].append(old)
    for item in rows:
        if not isinstance(item,dict) or not isinstance(item.get("record"),dict) or not isinstance(item.get("triage"),dict): continue
        r,t=item["record"],item["triage"]; ref=_reference(r,t,"ugly","pending")
        if ref["privacy_status"]=="restricted_quarantine_reference": t={**t,"privacy_flagged":True}
        shelf,reason=_shelf_for(t); ref=_reference(r,t,shelf,reason)
        identity=(ref["source_id"],ref["content_sha256"])
        previous=seen.get(identity)
        if previous is not None:
            buckets[previous]=[old for old in buckets[previous] if (str(old.get("source_id","unknown")),old.get("content_sha256"))!=identity]
        seen[identity]=shelf
        buckets[shelf].append(ref)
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
