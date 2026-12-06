import json

from aurora.global_knowledge_discovery import load_global_catalog
from aurora.worldwide_coverage import (
    WORLD_REGIONS, build_worldwide_coverage_plan, load_observed_records,
)


def test_every_world_region_and_subregion_is_in_scope():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert set(plan["regions_in_scope"]) == set(WORLD_REGIONS)
    assert plan["subregions_in_scope"] == sum(map(len, WORLD_REGIONS.values()))
    assert len(plan["regions"]) == 7


def test_global_sources_are_shared_discovery_leads_not_local_proof():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["source_counts"]["global"] > 0
    assert all("global_sources_are_shared_discovery_leads_not_proof_of_local_representation" in plan for _ in [0])
    assert all("gap_action" in row for row in plan["regions"])
    assert all(row["observed_explicitly_tagged_records"] == 0 for row in plan["regions"])


def test_noncertified_and_all_learning_pathways_are_in_scope():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["non_certified_knowledge_in_scope"] is True
    assert plan["certification_is_not_an_inclusion_filter"] is True
    assert {"informal", "experiential", "apprenticeship", "community_transmitted"} <= set(plan["learning_pathways"])
    assert "consent" in plan["indigenous_and_community_knowledge_policy"]


def test_explicit_record_tags_measure_region_language_subject_and_pathway():
    rows = [
        {"world_region": "Africa", "country_code": "NG", "language_code": "yo",
         "subject_ids": ["biology"], "learning_pathway": "apprenticeship"},
        {"region": "Asia", "country_codes": ["IN"], "languages": ["hi", "en"],
         "subject_id": "mathematics", "learning_pathways": ["informal", "community_transmitted"]},
    ]
    plan = build_worldwide_coverage_plan(load_global_catalog(), rows)
    observed = plan["observed_corpus"]
    assert observed["records_with_explicit_region"] == 2
    assert observed["region_record_counts"] == {"africa": 1, "asia": 1}
    assert observed["country_code_record_counts"] == {"IN": 1, "NG": 1}
    assert observed["language_record_counts"] == {"en": 1, "hi": 1, "yo": 1}
    assert observed["subject_record_counts"] == {"biology": 1, "mathematics": 1}
    assert observed["learning_pathway_record_counts"]["apprenticeship"] == 1


def test_publisher_location_and_url_do_not_infer_content_geography():
    rows = [
        {"provider": "European publisher", "url": "https://example.eu/article",
         "publisher_country": "DE", "title": "A study"},
        {"author_affiliation": "United States", "domain": "example.com"},
    ]
    observed = build_worldwide_coverage_plan(load_global_catalog(), rows)["observed_corpus"]
    assert observed["records_with_explicit_region"] == 0
    assert observed["records_with_unknown_or_untagged_region"] == 2
    assert observed["region_record_counts"] == {}


def test_language_is_not_inferred_from_region():
    rows = [{"world_region": "Africa", "country_code": "NG", "title": "Example"}]
    observed = build_worldwide_coverage_plan(load_global_catalog(), rows)["observed_corpus"]
    assert observed["records_with_explicit_region"] == 1
    assert observed["records_without_language_tags"] == 1


def test_jsonl_loader_counts_malformed_rows(tmp_path):
    source = tmp_path / "nested" / "sample.jsonl"
    source.parent.mkdir()
    source.write_text(json.dumps({"world_region": "Oceania"}) + "\n{bad json}\n", encoding="utf-8")
    records, stats = load_observed_records(tmp_path)
    assert len(records) == 1
    assert stats == {"files_seen": 1, "records_seen": 1, "malformed_rows": 1}


def test_plan_never_authorizes_fetch_or_training():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["source_directions_only"] is True
    assert plan["fetch_authorized"] is False
    assert plan["training_approved"] is False
    assert plan["training_started"] is False
