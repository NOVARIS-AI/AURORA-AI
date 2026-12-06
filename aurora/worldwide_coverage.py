"""Region-neutral worldwide knowledge discovery and evidence-based coverage.

Only explicit record geography/language/subject/pathway tags count as observed
coverage. Publisher headquarters, domain names, and source catalogue entries
never imply that content represents a place or community.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

WORLD_REGIONS = {
    "africa": ["north_africa", "west_africa", "central_africa", "east_africa", "southern_africa"],
    "asia": ["central_asia", "east_asia", "south_asia", "southeast_asia", "west_asia"],
    "europe": ["north_europe", "west_europe", "central_europe", "east_europe", "south_europe"],
    "north_america": ["canada", "united_states", "mexico", "central_america", "caribbean"],
    "south_america": ["andean", "brazil", "southern_cone", "guianas"],
    "oceania": ["australia", "new_zealand", "melanesia", "micronesia", "polynesia"],
    "antarctica": ["antarctic_research"],
}
PATHWAYS = [
    "formal", "non_formal", "informal", "experiential", "apprenticeship",
    "community_transmitted", "self_directed", "research", "mixed", "unknown",
]
REGION_ALIASES = {
    "north america": "north_america", "south america": "south_america",
    "central america": "north_america", "caribbean": "north_america",
    "oceania/pacific": "oceania", "pacific": "oceania",
}


def _strings(value: Any) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, list):
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]
    return []


def _region_for(record: dict[str, Any]) -> str | None:
    # Never infer from publisher, URL, provider, domain, author affiliation, or HQ.
    values = _strings(record.get("world_region")) + _strings(record.get("region"))
    values += _strings(record.get("geographic_regions"))
    for raw in values:
        key = raw.casefold().replace("-", "_").replace(" ", "_")
        key = REGION_ALIASES.get(raw.casefold(), key)
        if key in WORLD_REGIONS:
            return key
    return None


def load_observed_records(root_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    root = Path(root_dir)
    records: list[dict[str, Any]] = []
    stats = {"files_seen": 0, "records_seen": 0, "malformed_rows": 0}
    if not root.exists():
        return records, stats
    for path in sorted(root.rglob("*.jsonl")):
        stats["files_seen"] += 1
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        stats["malformed_rows"] += 1
                        continue
                    if isinstance(row, dict):
                        records.append(row)
                        stats["records_seen"] += 1
                    else:
                        stats["malformed_rows"] += 1
        except OSError:
            stats["malformed_rows"] += 1
    return records, stats


def build_worldwide_coverage_plan(
    catalog: dict[str, Any],
    records: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build source directions and measured coverage from explicitly tagged records."""
    sources = [
        (group["id"], source)
        for group in catalog.get("source_groups", [])
        for source in group.get("sources", [])
    ]
    global_sources = [
        {"source_id": source["id"], "source_group": group_id,
         "url": source.get("url"), "role": source.get("role"),
         "pathways": source.get("modes", []), "geography_scope": "global"}
        for group_id, source in sources
        if source.get("geography", "unknown") == "global"
    ]
    regional_sources = [
        {"source_id": source["id"], "source_group": group_id,
         "url": source.get("url"), "role": source.get("role"),
         "pathways": source.get("modes", []), "geography_scope": source.get("geography", "unknown")}
        for group_id, source in sources
        if source.get("geography", "unknown") not in {"global", "community_specific", "unknown"}
    ]
    community_sources = [
        {"source_id": source["id"], "source_group": group_id,
         "url": source.get("url"), "role": source.get("role"),
         "pathways": source.get("modes", []), "geography_scope": "community_specific"}
        for group_id, source in sources
        if source.get("geography") == "community_specific"
    ]

    observed = list(records)
    region_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    country_counts: Counter[str] = Counter()
    pathway_counts: Counter[str] = Counter()
    subject_counts: Counter[str] = Counter()
    region_subject: dict[str, Counter[str]] = defaultdict(Counter)
    unknown_geo = unknown_language = unknown_subject = 0
    for record in observed:
        region = _region_for(record)
        if region:
            region_counts[region] += 1
            for subject in _strings(record.get("subject_ids")) + _strings(record.get("subject_id")):
                subject_counts[subject] += 1
                region_subject[region][subject] += 1
        else:
            unknown_geo += 1
        languages = _strings(record.get("language_codes")) + _strings(record.get("language_code"))
        languages += _strings(record.get("languages")) + _strings(record.get("language"))
        if languages:
            language_counts.update(x.casefold() for x in languages)
        else:
            unknown_language += 1
        countries = _strings(record.get("country_codes")) + _strings(record.get("country_code"))
        country_counts.update(x.upper() for x in countries)
        pathways = _strings(record.get("learning_pathways")) + _strings(record.get("learning_pathway"))
        if pathways:
            pathway_counts.update(x.casefold() for x in pathways)
        else:
            pathway_counts["unknown"] += 1
        if not (_strings(record.get("subject_ids")) or _strings(record.get("subject_id"))):
            unknown_subject += 1

    region_rows = []
    for region, subregions in WORLD_REGIONS.items():
        count = region_counts[region]
        region_rows.append({
            "region": region,
            "subregions_to_discover": subregions,
            "observed_explicitly_tagged_records": count,
            "observed_subjects": dict(sorted(region_subject[region].items())),
            "regional_source_directions": [
                source for source in regional_sources
                if source["geography_scope"] in {f"regional_{region}", region}
            ],
            "community_source_directions": community_sources,
            "regional_content_status": "observed_tagged_records" if count else "not_yet_measured_or_no_explicit_tags",
            "pathways_to_discover": PATHWAYS,
            "gap_action": "discover original regional, national, local, language and community sources; record explicit content geography and language",
        })

    return {
        "schema_version": 2,
        "plan_type": "worldwide_balanced_knowledge_coverage",
        "geographic_scope": "all_world_regions_without_preferred_continent",
        "regions_in_scope": list(WORLD_REGIONS),
        "subregions_in_scope": sum(len(items) for items in WORLD_REGIONS.values()),
        "learning_pathways": PATHWAYS,
        "certification_is_not_an_inclusion_filter": True,
        "non_certified_knowledge_in_scope": True,
        "indigenous_and_community_knowledge_policy": "preserve provenance and community protocols; require consent and access checks; public visibility is not permission to collect or train",
        "global_sources_are_shared_discovery_leads_not_proof_of_local_representation": True,
        "geography_inference_policy": "only explicit record-level geographic tags count; never infer from publisher HQ, URL, domain, author affiliation or source catalogue scope",
        "language_inference_policy": "only explicit source language tags count; never assume English or infer language from geography",
        "coverage_is_observed_not_assumed": True,
        "source_directions_only": True,
        "fetch_authorized": False,
        "training_approved": False,
        "training_started": False,
        "observed_corpus": {
            "records_seen": len(observed),
            "records_with_explicit_region": sum(region_counts.values()),
            "records_with_unknown_or_untagged_region": unknown_geo,
            "records_with_language_tags": len(observed) - unknown_language,
            "records_without_language_tags": unknown_language,
            "records_without_subject_tags": unknown_subject,
            "region_record_counts": dict(region_counts),
            "country_code_record_counts": dict(country_counts),
            "language_record_counts": dict(language_counts),
            "learning_pathway_record_counts": dict(pathway_counts),
            "subject_record_counts": dict(subject_counts),
            "training_approved_by_this_report": False,
        },
        "regions": region_rows,
        "source_counts": {
            "global": len(global_sources),
            "regional": len(regional_sources),
            "community_specific": len(community_sources),
        },
    }
