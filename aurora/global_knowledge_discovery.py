"""Open-world routing from subjects to registered global knowledge sources.

This module produces directions to original sources. It never downloads, embeds,
or fabricates educational content.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def load_global_catalog(path: str | Path = "configs/global-knowledge-discovery.json") -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    validate_global_catalog(catalog)
    return catalog


def validate_global_catalog(catalog: dict[str, Any]) -> None:
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 1:
        raise ValueError("global discovery catalogue must have schema_version=1")
    if catalog.get("purpose", "").find("Directions") < 0:
        raise ValueError("catalogue purpose must identify source directions")
    groups = catalog.get("source_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("source_groups must be a non-empty list")
    seen: set[str] = set()
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("sources"), list):
            raise ValueError("each source group must contain a sources list")
        for source in group["sources"]:
            if not isinstance(source, dict):
                raise ValueError("each source must be an object")
            source_id = source.get("id")
            if not isinstance(source_id, str) or not source_id.strip() or source_id in seen:
                raise ValueError(f"missing or duplicate source id: {source_id!r}")
            seen.add(source_id)
            if not isinstance(source.get("name"), str) or not source["name"].strip():
                raise ValueError(f"source {source_id} needs a name")
            url = source.get("url", "")
            if url:
                parsed = urlparse(url)
                if parsed.scheme != "https" or not parsed.netloc:
                    raise ValueError(f"source {source_id} must use an HTTPS discovery URL")
            if not isinstance(source.get("modes"), list) or not source["modes"]:
                raise ValueError(f"source {source_id} needs learning pathway modes")
            if not isinstance(source.get("subject_domains"), list):
                raise ValueError(f"source {source_id} needs subject_domains")
            if source.get("content_fetch") is None or source.get("rights_review") is None:
                raise ValueError(f"source {source_id} needs content_fetch and rights_review directions")
    contract = catalog.get("discovery_contract", {})
    required = (
        "output_is_source_directions_not_corpus",
        "never_embed_source_content_in_discovery_plan",
        "source_discovery_never_grants_training_permission",
        "preserve_non_certified_candidates",
    )
    if any(contract.get(key) is not True for key in required):
        raise ValueError("catalogue is missing a required preserve-first discovery policy")


def _subject_tags(subject: dict[str, Any]) -> set[str]:
    subject_id = subject.get("id", "")
    tags = {"all"}
    prefix = subject_id.split(".", 1)[0]
    tags.add(prefix)
    mapping = {
        "science": {"natural_sciences", "all_research"},
        "computing": {"computing", "all_technical", "all_research"},
        "engineering": {"engineering", "vocational", "trades", "all_technical"},
        "trades": {"vocational", "trades", "skills", "occupations", "all_technical"},
        "agriculture": {"agriculture", "vocational", "skills"},
        "health": {"health", "medicine", "biology", "all_research"},
        "business": {"business", "economics", "social_sciences"},
        "social": {"social_sciences", "economics", "development", "policy"},
        "humanities": {"humanities", "culture", "languages"},
        "language": {"language", "culture", "humanities"},
        "arts": {"humanities", "culture"},
        "education": {"education", "skills"},
        "services": {"services", "vocational", "occupations", "skills"},
        "environment": {"environment", "agriculture", "all_research"},
        "local": {"local_knowledge", "crafts", "culture", "community_practices"},
        "interdisciplinary": {"all_research", "science", "computing", "engineering"},
        "law": {"policy", "social_sciences"},
    }
    tags.update(mapping.get(prefix, set()))
    if subject_id == "knowledge.general":
        tags.update({"all_formal_fields", "all_research", "vocational", "skills", "occupations"})
    return tags


def route_subject_to_sources(
    subject: dict[str, Any],
    catalog: dict[str, Any],
    *,
    learning_pathway: str = "unknown",
    geography: str = "global",
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Return source directions, never source content or a fetch authorization."""
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    if learning_pathway not in {
        "formal", "non_formal", "informal", "experiential", "apprenticeship",
        "community_transmitted", "self_directed", "research", "mixed", "unknown",
    }:
        raise ValueError("unsupported learning pathway")
    tags = _subject_tags(subject)
    routes = []
    for group in catalog["source_groups"]:
        for source in group["sources"]:
            modes = set(source["modes"])
            if learning_pathway not in {"unknown", "mixed"} and learning_pathway not in modes:
                continue
            domains = set(source["subject_domains"])
            if not (domains & tags or "all" in domains or "broad_discovery" in domains):
                continue
            source_geo = source.get("geography", "global")
            if geography not in {"global", "unknown"} and source_geo not in {
                "global", geography, "community_specific",
            }:
                continue
            routes.append({
                "source_id": source["id"],
                "source_name": source["name"],
                "source_group": group["id"],
                "discovery_url": source.get("url") or None,
                "source_role": source["role"],
                "geography_scope": source_geo,
                "learning_pathways": source["modes"],
                "subject_domains": source["subject_domains"],
                "content_fetch_direction": source["content_fetch"],
                "rights_review_direction": source["rights_review"],
                "status": source["status"],
                "fetch_authorized": False,
                "content_included": False,
            })
    return routes[:limit]


def build_global_discovery_plan(
    ontology: dict[str, Any],
    catalog: dict[str, Any],
    *,
    subject_ids: list[str] | None = None,
    learning_pathways: list[str] | None = None,
    geography: str = "global",
    per_subject_source_limit: int = 12,
) -> dict[str, Any]:
    subjects = ontology.get("subjects", [])
    by_id = {row["id"]: row for row in subjects}
    selected = subjects if not subject_ids else [by_id[x] for x in subject_ids if x in by_id]
    unknown_ids = sorted(set(subject_ids or []) - set(by_id))
    pathways = learning_pathways or ["formal", "non_formal", "informal", "experiential",
                                     "apprenticeship", "community_transmitted", "self_directed", "research"]
    plans = []
    for subject in selected:
        for pathway in pathways:
            routes = route_subject_to_sources(
                subject, catalog, learning_pathway=pathway,
                geography=geography, limit=per_subject_source_limit,
            )
            plans.append({
                "subject_id": subject["id"],
                "subject_label": subject["label"],
                "learning_pathway": pathway,
                "credential_status_filter": None,
                "certification_required": False,
                "source_directions": routes,
                "source_direction_count": len(routes),
                "discovery_query_template": (
                    f'{subject["label"]} learning resources explanations skills research '
                    f'{pathway.replace("_", " ")}'
                ),
                "fetch_authorized": False,
            })
    return {
        "schema_version": 1,
        "plan_type": "source_directions_only",
        "ontology_id": ontology.get("ontology_id"),
        "ontology_version": ontology.get("version"),
        "catalog_id": catalog.get("catalog_id"),
        "catalog_version": catalog.get("version"),
        "geography": geography,
        "subjects_planned": len(selected),
        "pathway_plans": len(plans),
        "unknown_subject_ids_preserved_for_extension": unknown_ids,
        "non_certified_and_informal_learning_included": True,
        "certification_used_as_exclusion_filter": False,
        "source_content_embedded": False,
        "fetch_authorized": False,
        "training_approved": False,
        "training_started": False,
        "plans": plans,
    }
