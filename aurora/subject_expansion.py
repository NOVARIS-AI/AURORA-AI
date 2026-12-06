"""Open-world subject expansion directions; proposals never mutate the canonical ontology."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from aurora.subject_ontology import validate_ontology

TERM_FIELDS = (
    "subject", "subjects", "subject_area", "subject_areas", "discipline",
    "disciplines", "field", "fields", "category", "categories", "topic",
    "topics", "tags", "keywords", "skills", "practice", "methods",
)
EXPANSION_AXES = (
    "subdisciplines_and_specialisms",
    "related_and_interdisciplinary_fields",
    "methods_tools_and_techniques",
    "practical_skills_and_trades",
    "emerging_and_frontier_fields",
    "local_regional_and_indigenous_knowledge",
    "historical_and_obsolete_fields",
    "alternative_names_and_translations",
    "formal_curricula_and_qualifications",
    "informal_experiential_and_apprenticeship_learning",
)


def _terms(value: Any) -> list[str]:
    if isinstance(value, str):
        raw = re.split(r"[;|,\n]+", value)
    elif isinstance(value, list):
        raw = [str(item) for item in value if isinstance(item, (str, int, float))]
    else:
        return []
    return [item.strip() for item in raw if 2 <= len(item.strip()) <= 120]


def _normal(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug[:72] or "unclassified"


def _known_terms(ontology: dict[str, Any]) -> set[str]:
    return {
        _normal(term)
        for row in ontology["subjects"]
        for term in [row["id"], row["label"], *row.get("aliases", [])]
    }


def collect_unmapped_subject_proposals(
    records: Iterable[dict[str, Any]], ontology: dict[str, Any], *, limit: int = 500
) -> list[dict[str, Any]]:
    """Extract only structured taxonomy-like fields; retain provenance and avoid guessing from prose."""
    if not 1 <= limit <= 5000:
        raise ValueError("limit must be between 1 and 5000")
    known = _known_terms(ontology)
    proposals: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        source_id = str(record.get("source_id") or record.get("provider") or "unknown")
        source_url = record.get("source_url") or record.get("url")
        record_id = str(record.get("record_id") or record.get("id") or "")
        for field in TERM_FIELDS:
            for label in _terms(record.get(field)):
                normalized = _normal(label)
                if normalized in known or len(normalized) < 3:
                    continue
                key = normalized
                item = proposals.setdefault(key, {
                    "proposal_id": "proposal." + _slug(label),
                    "label": label,
                    "normalized_label": normalized,
                    "candidate_type": "unverified_subject_or_skill",
                    "evidence_count": 0,
                    "source_ids": [],
                    "source_urls": [],
                    "record_ids": [],
                    "observed_fields": [],
                    "status": "proposed_unverified",
                    "canonical_ontology_mutation": False,
                    "truth_verified": False,
                    "training_approved": False,
                })
                item["evidence_count"] += 1
                if source_id not in item["source_ids"]:
                    item["source_ids"].append(source_id)
                if isinstance(source_url, str) and source_url.startswith("https://") and source_url not in item["source_urls"]:
                    item["source_urls"].append(source_url)
                if record_id and record_id not in item["record_ids"]:
                    item["record_ids"].append(record_id)
                if field not in item["observed_fields"]:
                    item["observed_fields"].append(field)
        if len(proposals) >= limit:
            break
    return sorted(proposals.values(), key=lambda row: (-row["evidence_count"], row["normalized_label"]))[:limit]


def build_subject_expansion_plan(
    ontology: dict[str, Any], proposals: list[dict[str, Any]] | None = None, *,
    max_directions: int = 5000
) -> dict[str, Any]:
    validate_ontology(ontology)
    proposals = proposals or []
    if not 1 <= max_directions <= 20000:
        raise ValueError("max_directions must be between 1 and 20000")
    anchors = [
        {"anchor_id": row["id"], "label": row["label"], "anchor_type": "canonical_subject"}
        for row in ontology["subjects"]
    ]
    anchors.extend({
        "anchor_id": row["proposal_id"], "label": row["label"],
        "anchor_type": "unverified_proposal",
    } for row in proposals)
    directions = []
    for anchor in anchors:
        for axis in EXPANSION_AXES:
            digest = hashlib.sha256((anchor["anchor_id"] + "|" + axis).encode()).hexdigest()[:16]
            directions.append({
                "direction_id": digest,
                **anchor,
                "expansion_axis": axis,
                "investigation_prompt": f"Discover and map {axis.replace('_', ' ')} for {anchor['label']}; preserve source-native terminology and disagreements.",
                "geography": "global",
                "learning_pathways": [
                    "formal", "non_formal", "informal", "experiential",
                    "apprenticeship", "community_transmitted", "self_directed",
                ],
                "certification_required": False,
                "fetch_authorized": False,
                "content_embedded": False,
                "canonical_ontology_mutation": False,
                "training_approved": False,
            })
            if len(directions) >= max_directions:
                break
        if len(directions) >= max_directions:
            break
    return {
        "schema_version": 1,
        "ontology_version": ontology.get("version"),
        "scope": "open_world_global",
        "canonical_subject_count": len(ontology["subjects"]),
        "unverified_proposal_count": len(proposals),
        "direction_count": len(directions),
        "expansion_axes": list(EXPANSION_AXES),
        "directions": directions,
        "proposals": proposals,
        "limitations": [
            "Directions are investigation plans, not evidence that a field exists or is established.",
            "Proposals are extracted from structured source metadata and remain unverified.",
            "No content is fetched, copied, translated, or added to the canonical ontology.",
            "Source discovery does not grant reuse or training rights.",
        ],
        "fetch_authorized": False,
        "training_approved": False,
    }


def read_jsonl(paths: list[str]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSONL") from exc
                if isinstance(item, dict):
                    records.append(item)
    return records
