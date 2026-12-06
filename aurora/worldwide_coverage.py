"""Worldwide, region-neutral discovery planning for AURORA.

This is an AI data-routing layer, not a continent-specific curriculum. It
keeps all world regions in scope, separates global from regional sources,
and reports missing regional source coverage instead of silently substituting
European or US sources. It emits directions only: no fetching or training.
"""
from __future__ import annotations

from typing import Any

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
    "community_transmitted", "self_directed", "research",
]


def build_worldwide_coverage_plan(catalog: dict[str, Any]) -> dict[str, Any]:
    """Create a balanced region × pathway coverage map from source directions."""
    sources = [
        (group["id"], source)
        for group in catalog.get("source_groups", [])
        for source in group.get("sources", [])
    ]
    global_sources = [
        {"source_id": source["id"], "source_group": group_id,
         "url": source.get("url"), "role": source.get("role"),
         "pathways": source.get("modes", []), "geography_scope": source.get("geography", "unknown")}
        for group_id, source in sources
        if source.get("geography", "global") == "global"
    ]
    regional_sources = [
        {"source_id": source["id"], "source_group": group_id,
         "url": source.get("url"), "role": source.get("role"),
         "pathways": source.get("modes", []), "geography_scope": source.get("geography", "unknown")}
        for group_id, source in sources
        if source.get("geography", "global") not in {"global", "community_specific", "unknown"}
    ]
    community_sources = [
        {"source_id": source["id"], "source_group": group_id,
         "url": source.get("url"), "role": source.get("role"),
         "pathways": source.get("modes", []), "geography_scope": source.get("geography", "unknown")}
        for group_id, source in sources
        if source.get("geography") == "community_specific"
    ]

    regions = []
    for region, subregions in WORLD_REGIONS.items():
        regions.append({
            "region": region,
            "subregions": subregions,
            "global_source_directions": global_sources,
            "regional_source_directions": [
                source for source in regional_sources
                if source["geography_scope"] in {f"regional_{region}", region}
            ],
            "community_source_directions": community_sources,
            "pathways_to_discover": PATHWAYS,
            "regional_source_gap": not any(
                source["geography_scope"] in {f"regional_{region}", region}
                for source in regional_sources
            ),
            "gap_action": "discover region-, country-, language- and community-origin sources; do not treat global catalogues as sufficient local coverage",
        })
    return {
        "schema_version": 1,
        "plan_type": "worldwide_balanced_source_coverage",
        "geographic_scope": "all_world_regions_without_preferred_continent",
        "regions_in_scope": list(WORLD_REGIONS),
        "subregions_in_scope": sum(len(items) for items in WORLD_REGIONS.values()),
        "learning_pathways": PATHWAYS,
        "global_sources_are_shared_baseline_not_local_representatives": True,
        "regional_gaps_are_explicit_not_silently_filled": True,
        "non_certified_knowledge_in_scope": True,
        "indigenous_and_community_knowledge_policy": "discover with community provenance, consent, access protocols and restrictions; do not assume public availability permits collection or model training",
        "certification_is_not_an_inclusion_filter": True,
        "source_directions_only": True,
        "fetch_authorized": False,
        "training_approved": False,
        "training_started": False,
        "regions": regions,
        "source_counts": {
            "global": len(global_sources),
            "regional": len(regional_sources),
            "community_specific": len(community_sources),
        },
    }
