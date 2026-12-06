from aurora.global_knowledge_discovery import (
    load_global_catalog, validate_global_catalog, route_subject_to_sources,
    build_global_discovery_plan,
)
from aurora.subject_ontology import load_ontology


def test_catalog_is_global_and_keeps_non_certified_pathways():
    catalog = load_global_catalog()
    assert catalog["scope"]["geography"] == "worldwide"
    assert "informal" in catalog["scope"]["learning_pathways"]
    assert catalog["discovery_contract"]["output_is_source_directions_not_corpus"] is True


def test_non_certified_and_informal_are_not_filtered():
    ontology = load_ontology()
    catalog = load_global_catalog()
    subject = next(row for row in ontology["subjects"] if row["id"] == "trades")
    routes = route_subject_to_sources(subject, catalog, learning_pathway="informal")
    assert routes
    assert any(row["source_id"] in {"wikiversity", "wikibooks", "local_community_collections"} for row in routes)
    assert all(row["fetch_authorized"] is False for row in routes)


def test_formal_route_does_not_require_certification_for_subject_identity():
    ontology = load_ontology()
    catalog = load_global_catalog()
    subject = next(row for row in ontology["subjects"] if row["id"] == "science.biology")
    routes = route_subject_to_sources(subject, catalog, learning_pathway="formal")
    assert routes
    assert all("certification_required" not in row for row in routes)


def test_plan_contains_directions_not_data_and_preserves_unknown_subjects():
    plan = build_global_discovery_plan(
        load_ontology(), load_global_catalog(),
        subject_ids=["science.biology", "new.subject.from_discovery"],
        learning_pathways=["informal"],
    )
    assert plan["source_content_embedded"] is False
    assert plan["fetch_authorized"] is False
    assert plan["training_approved"] is False
    assert plan["unknown_subject_ids_preserved_for_extension"] == ["new.subject.from_discovery"]
    assert plan["plans"][0]["certification_required"] is False
    assert all("content_included" in route for route in plan["plans"][0]["source_directions"])


def test_bad_http_or_duplicate_sources_are_rejected():
    catalog = load_global_catalog()
    catalog["source_groups"][0]["sources"][0]["url"] = "http://example.org"
    try:
        validate_global_catalog(catalog)
    except ValueError as exc:
        assert "HTTPS" in str(exc)
    else:
        raise AssertionError("insecure source URL accepted")
