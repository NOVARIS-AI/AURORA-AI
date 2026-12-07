"""Conservative enrichment of explicit source-native knowledge metadata.

This module normalizes structured metadata only. It never guesses geography from
publisher location, URLs, author affiliation, or free-text content.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

REGION_ALIASES = {
    "africa": "africa", "asia": "asia", "europe": "europe",
    "north america": "north_america", "north_america": "north_america",
    "south america": "south_america", "south_america": "south_america",
    "oceania": "oceania", "pacific": "oceania", "antarctica": "antarctica",
}
PATHWAY_ALIASES = {
    "formal": "formal", "school": "formal", "university": "formal",
    "non-formal": "non_formal", "non formal": "non_formal",
    "informal": "informal", "experiential": "experiential",
    "apprenticeship": "apprenticeship", "community": "community_transmitted",
    "community-transmitted": "community_transmitted",
    "community_transmitted": "community_transmitted",
    "self-directed": "self_directed", "self_directed": "self_directed",
    "research": "research", "vocational": "vocational",
}
FIELD_ALIASES = {
    "world_region": ("world_region", "region", "geographic_region"),
    "country_codes": ("country_codes", "country_code", "iso_country_code"),
    "language_codes": ("language_codes", "language_code", "source_language", "language"),
    "subject_ids": ("subject_ids", "subject_id", "subject_codes", "field_of_study_ids"),
    "learning_pathways": ("learning_pathways", "learning_pathway", "education_mode"),
}


def _values(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, list):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return []


def _first_explicit(record: dict[str, Any], keys: tuple[str, ...]) -> tuple[list[str], str | None]:
    for key in keys:
        vals = _values(record.get(key))
        if vals:
            return vals, key
    return [], None


def enrich_record_metadata(record: dict[str, Any]) -> dict[str, Any]:
    """Return auditable normalized metadata; missing values remain unresolved."""
    result: dict[str, Any] = {
        "schema_version": 1,
        "method": "structured_source_metadata_normalization",
        "inference_from_free_text": False,
        "publisher_or_author_location_used": False,
        "fields": {},
        "unresolved_fields": [],
    }
    for field, aliases in FIELD_ALIASES.items():
        values, source_field = _first_explicit(record, aliases)
        normalized: list[str] = []
        if field == "world_region":
            for value in values:
                key = value.casefold().replace("-", "_").replace(" ", "_")
                normalized.append(REGION_ALIASES.get(value.casefold(), REGION_ALIASES.get(key, key)))
        elif field == "country_codes":
            normalized = [v.upper() for v in values]
        elif field == "language_codes":
            normalized = [v.replace("_", "-").casefold() for v in values]
        elif field == "learning_pathways":
            for value in values:
                normalized.append(PATHWAY_ALIASES.get(value.casefold(), value.casefold().replace("-", "_").replace(" ", "_")))
        else:
            normalized = [v.casefold() for v in values]
        if normalized:
            result["fields"][field] = {
                "values": list(dict.fromkeys(normalized)),
                "evidence": "explicit_structured_source_field",
                "source_field": source_field,
                "confidence": "source_asserted_not_independently_verified",
            }
        else:
            result["unresolved_fields"].append(field)
    return result


def enrich_records(records: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output = []
    unresolved = Counter()
    for record in records:
        enriched = enrich_record_metadata(record)
        output.append({**record, "_aurora_metadata_enrichment": enriched})
        unresolved.update(enriched["unresolved_fields"])
    return output, {
        "records_processed": len(output),
        "unresolved_field_counts": dict(sorted(unresolved.items())),
        "method": "structured_source_metadata_normalization",
        "free_text_mining": False,
        "geography_guessed_from_publisher_or_url": False,
        "training_approved": False,
        "training_started": False,
    }


def load_jsonl(root: str | Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    malformed = 0
    path_root = Path(root)
    paths = [path_root] if path_root.is_file() else sorted(path_root.rglob("*.jsonl"))
    for path in paths:
        if not path.is_file() or "triage" in path.parts:
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                if isinstance(row, dict):
                    records.append(row)
                else:
                    malformed += 1
    return records, malformed
