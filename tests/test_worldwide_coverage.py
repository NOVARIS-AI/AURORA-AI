from aurora.global_knowledge_discovery import load_global_catalog
from aurora.worldwide_coverage import WORLD_REGIONS, build_worldwide_coverage_plan


def test_every_world_region_and_subregion_is_in_scope():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert set(plan["regions_in_scope"]) == set(WORLD_REGIONS)
    assert plan["subregions_in_scope"] == sum(map(len, WORLD_REGIONS.values()))
    assert len(plan["regions"]) == 7


def test_global_sources_are_shared_and_regional_gaps_are_explicit():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["source_counts"]["global"] > 0
    assert all(row["global_source_directions"] for row in plan["regions"])
    assert all("regional_gaps_are_explicit_not_silently_filled" in plan for _ in [0])
    assert all("gap_action" in row for row in plan["regions"])


def test_europe_and_us_are_not_default_or_preferred():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["geographic_scope"] == "all_world_regions_without_preferred_continent"
    assert set(plan["regions_in_scope"]) >= {"africa", "asia", "europe", "north_america", "south_america", "oceania", "antarctica"}
    for region in plan["regions"]:
        assert region["pathways_to_discover"] == plan["learning_pathways"]


def test_community_and_non_certified_knowledge_are_included_with_protocols():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["non_certified_knowledge_in_scope"] is True
    assert "consent" in plan["indigenous_and_community_knowledge_policy"]
    assert plan["certification_is_not_an_inclusion_filter"] is True
    assert plan["source_counts"]["community_specific"] > 0


def test_plan_never_authorizes_fetch_or_training():
    plan = build_worldwide_coverage_plan(load_global_catalog())
    assert plan["source_directions_only"] is True
    assert plan["fetch_authorized"] is False
    assert plan["training_approved"] is False
    assert plan["training_started"] is False
