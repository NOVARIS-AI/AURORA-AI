"""Build source-native multilingual search directions without fetching content."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from aurora.global_knowledge_discovery import route_subject_to_sources


def load_query_profiles(path: str | Path = "configs/source-query-profiles.json") -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        profiles = json.load(handle)
    validate_query_profiles(profiles)
    return profiles


def validate_query_profiles(profiles: dict[str, Any], catalog: dict[str, Any] | None = None) -> None:
    if profiles.get("schema_version") != 1:
        raise ValueError("query profiles must use schema_version=1")
    rows = profiles.get("profiles")
    if not isinstance(rows, list) or not rows:
        raise ValueError("query profiles must contain profiles")
    seen = set()
    for row in rows:
        source_id = row.get("source_id")
        if not isinstance(source_id, str) or not source_id or source_id in seen:
            raise ValueError(f"missing or duplicate query profile source_id: {source_id!r}")
        seen.add(source_id)
        if row.get("method") not in {
            "official_api", "official_api_and_repository_tree", "source_native_catalogue_search",
            "source_native_subject_catalogue", "source_native_course_search",
            "source_native_resource_search", "official_vocabulary_and_api",
            "official_download_or_api", "source_native_search", "repository_catalogue_search",
            "community_authorized_discovery",
        }:
            raise ValueError(f"unsupported discovery method for {source_id}")
        if not isinstance(row.get("query_template"), str) or "{subject_terms}" not in row["query_template"]:
            raise ValueError(f"query template for {source_id} must include {{subject_terms}}")
        if not isinstance(row.get("bounded_pages"), int) or row["bounded_pages"] < 1:
            raise ValueError(f"query profile {source_id} needs a positive page bound")
        if row.get("docs_url") and not row["docs_url"].startswith("https://"):
            raise ValueError(f"query profile {source_id} docs_url must use HTTPS")
    if catalog is not None:
        catalog_ids = {
            source["id"] for group in catalog.get("source_groups", [])
            for source in group.get("sources", [])
        }
        unknown = seen - catalog_ids
        if unknown:
            raise ValueError(f"query profiles reference unknown sources: {sorted(unknown)}")


def _language_code(value: str) -> str:
    value = value.strip()
    if value == "und":
        return value
    if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", value):
        raise ValueError(f"invalid language tag: {value!r}")
    return value


def _terms(subject: dict[str, Any], language: str) -> tuple[list[str], bool, str]:
    localized = subject.get("localized_labels", {})
    label = localized.get(language) if isinstance(localized, dict) else None
    if label:
        aliases = subject.get("localized_aliases", {}).get(language, [])
        return list(dict.fromkeys([label, *aliases])), False, "verified_localized_label_field"
    base = [subject.get("label", "")]
    base.extend(subject.get("aliases", []))
    terms = [term.strip() for term in base if isinstance(term, str) and term.strip()]
    if language in {"en", "und"}:
        return list(dict.fromkeys(terms)), False, "ontology_terms"
    return list(dict.fromkeys(terms)), True, "original_terms_only_translation_not_performed"


def build_source_query_tasks(
    ontology: dict[str, Any],
    catalog: dict[str, Any],
    profiles: dict[str, Any],
    *,
    subject_ids: list[str] | None = None,
    learning_pathways: list[str] | None = None,
    languages: list[str] | None = None,
    geography: str = "global",
    per_subject_source_limit: int = 12,
    subject_proposals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_query_profiles(profiles, catalog)
    by_profile = {row["source_id"]: row for row in profiles["profiles"]}
    by_id = {row["id"]: row for row in ontology.get("subjects", [])}
    selected = list(by_id.values()) if subject_ids is None else [by_id[x] for x in subject_ids if x in by_id]
    unknown = sorted(set(subject_ids or []) - set(by_id))
    proposal_rows = []
    for proposal in subject_proposals or []:
        label = proposal.get("label")
        proposal_id = proposal.get("proposal_id")
        if isinstance(label, str) and label.strip() and isinstance(proposal_id, str) and proposal_id.strip():
            proposal_rows.append({
                "id": proposal_id,
                "label": label.strip(),
                "aliases": [],
                "subject_type": "unverified_proposal",
                "proposal_status": proposal.get("status", "proposed_unverified"),
            })
    pathways = learning_pathways or [
        "formal", "non_formal", "informal", "experiential", "apprenticeship",
        "community_transmitted", "self_directed", "research",
    ]
    languages = [_language_code(code) for code in (languages or ["en"])]
    tasks = []
    for subject in [*selected, *proposal_rows]:
        for pathway in pathways:
            routes = route_subject_to_sources(
                subject, catalog, learning_pathway=pathway,
                geography=geography, limit=per_subject_source_limit,
            )
            for language in languages:
                terms, localization_required, term_origin = _terms(subject, language)
                term_string = " OR ".join(f'"{term}"' for term in terms)
                for route in routes:
                    profile = by_profile.get(route["source_id"], profiles["fallback_profile"])
                    template = profile["query_template"]
                    query = template.replace("{subject_terms}", term_string).replace(
                        "{learning_pathway}", pathway.replace("_", " ")
                    )
                    tasks.append({
                        "task_id": f'{subject["id"]}:{pathway}:{language}:{route["source_id"]}',
                        "subject_id": subject["id"],
                        "subject_label": subject["label"],
                        "subject_type": subject.get("subject_type", "canonical_subject"),
                        "proposal_status": subject.get("proposal_status"),
                        "learning_pathway": pathway,
                        "credential_status_filter": None,
                        "certification_required": False,
                        "query_language": language,
                        "query_terms": terms,
                        "query_terms_origin": term_origin,
                        "query": query,
                        "localization_required": localization_required,
                        "translation_performed": False,
                        "source_id": route["source_id"],
                        "source_name": route["source_name"],
                        "discovery_method": profile["method"],
                        "discovery_url": route["discovery_url"],
                        "documentation_url": profile.get("docs_url"),
                        "query_fields": profile.get("query_fields", []),
                        "pagination_strategy": profile.get("pagination", "source_defined"),
                        "maximum_pages": profile.get("bounded_pages", 1),
                        "source_notes": profile.get("notes", "Use documented source-native discovery."),
                        "fetch_authorized": False,
                        "content_embedded": False,
                        "training_approved": False,
                    })
    return {
        "schema_version": 1,
        "plan_type": "source_native_query_directions_only",
        "ontology_version": ontology.get("version"),
        "catalog_version": catalog.get("version"),
        "query_profiles_version": profiles.get("version"),
        "geography": geography,
        "languages": languages,
        "subject_count": len(selected),
        "unverified_proposal_count": len(proposal_rows),
        "pathway_count": len(pathways),
        "query_task_count": len(tasks),
        "unknown_subject_ids_preserved_for_extension": unknown,
        "formal_and_non_certified_learning_included": True,
        "source_content_embedded": False,
        "translation_performed": False,
        "automatic_fetch": False,
        "training_approved": False,
        "proposal_tasks_are_unverified": True,
        "tasks": tasks,
    }
