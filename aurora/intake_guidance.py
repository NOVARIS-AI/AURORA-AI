"""Guidance-based text intake triage: prioritise without silently deleting knowledge."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

class IntakeGuidanceError(ValueError):
    pass

def load_guidance(path: str|Path) -> dict[str,Any]:
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("mode")!="discover_score_preserve" or data.get("active_modality")!="text":
        raise IntakeGuidanceError("Guidance must use discover_score_preserve for text.")
    return data

def score_text_record(record: dict[str,Any], guidance: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(record,dict):
        raise IntakeGuidanceError("Each candidate must be a JSON object.")
    score=0; reasons=[]
    for key,points in guidance["priority_signals"].items():
        field=key.removeprefix("source_").replace("_"," ")
        # Map policy signals to common metadata fields, without requiring a specific source schema.
        checks={
            "has_revision_or_publication_identity": any(record.get(k) for k in ("revision_id","revision_timestamp","publication_year","published_at")),
            "has_author_or_institution": any(record.get(k) for k in ("author","authors","institution","publisher")),
            "has_references_or_citations": any(record.get(k) for k in ("references","reference_urls","citations","external_links")),
            "has_method_or_evidence_detail": any(record.get(k) for k in ("methods","methodology","evidence","abstract","definition_text")),
            "has_stable_identifiers": any(record.get(k) for k in ("source_id","page_id","entity_id","doi","record_id")),
            "has_relevant_cross_modal_metadata": any(record.get(k) for k in ("caption","transcript","annotations","media_urls","linked_assets","modality_links")),
            "is_primary_or_official_for_its_claim_scope": record.get("source_type") in {"primary","official","institutional"} or record.get("official_source") is True
        }
        if checks.get(field,False):
            score+=int(points); reasons.append(key)
    cautions=[]
    if not any(record.get(k) for k in ("author","authors","institution","publisher")):
        cautions.append("origin_or_author_not_captured")
    if not any(record.get(k) for k in ("references","reference_urls","citations","external_links")):
        cautions.append("references_not_captured")
    if record.get("possible_personal_data"):
        cautions.append("privacy_assessment_required")
    if record.get("reuse_status") in {"unknown","missing","not_assessed"} or not record.get("reuse_status"):
        cautions.append("reuse_terms_not_assessed")
    # A score only sets collection priority. It never says that a claim is true.
    priority="high" if score>=7 else "normal" if score>=3 else "low"
    return {
        "candidate_id":str(record.get("source_id") or record.get("page_id") or record.get("id") or ""),
        "intake_priority":priority,
        "priority_score":score,
        "priority_reasons":reasons,
        "caution_flags":cautions,
        "preserve_record":True,
        "truth_status":"unverified",
        "training_status":"not_assessed_not_approved",
        "training_approved":False
    }

def triage_records(records:list[dict[str,Any]],guidance:dict[str,Any])->dict[str,Any]:
    assessed=[{"record":r,"triage":score_text_record(r,guidance)} for r in records]
    return {
      "schema_version":1,
      "mode":"discover_score_preserve",
      "modality":"text",
      "records":assessed,
      "summary":{"records_seen":len(records),"preserved":sum(x["triage"]["preserve_record"] for x in assessed),
        "high_priority":sum(x["triage"]["intake_priority"]=="high" for x in assessed),
        "training_approved":False,"training_started":False,"binary_assets_downloaded":False}
    }
