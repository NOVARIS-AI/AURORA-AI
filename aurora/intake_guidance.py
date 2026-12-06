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
        field=key.removeprefix("source_")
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
        "training_approved":False,
        **classify_learning_record(
            record,
            evidence_status=record.get("evidence_status", "unknown"),
            quality_status=record.get("quality_status", "unknown"),
            safety_status=record.get("safety_status", "unknown"),
        )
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


# Preserve-first label vocabulary for the text Knowledge Ocean.
GOOD_BAD_UGLY_LABELS = {
    'good': 'supported_with_independent_evidence',
    'bad': 'refuted_or_contradicted_with_evidence',
    'ugly': 'low_quality_or_misleading_or_harmful_context',
    'disputed': 'credible_sources_disagree',
    'unknown': 'insufficient_evidence_or_not_assessed',
}


def classify_learning_record(record, *, evidence_status='unknown', quality_status='unknown', safety_status='unknown'):
    """Assign provisional learning labels; never discard or certify a record."""
    if evidence_status == 'supported':
        label = 'good'
    elif evidence_status == 'refuted':
        label = 'bad'
    elif evidence_status == 'disputed':
        label = 'disputed'
    elif quality_status in {'low_quality', 'spam', 'misleading'} or safety_status == 'sensitive':
        label = 'ugly'
    else:
        label = 'unknown'
    return {
        'learning_label': label,
        'learning_label_meaning': GOOD_BAD_UGLY_LABELS[label],
        'preserve_record': True,
        'truth_status': evidence_status if evidence_status in {'supported', 'refuted', 'disputed'} else 'unverified',
        'quality_status': quality_status,
        'safety_status': safety_status,
        'training_eligible': False,
        'note': 'Labels are provisional evidence-aware annotations, not a verdict from popularity or model agreement.'
    }
