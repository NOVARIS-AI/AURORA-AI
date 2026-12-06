from aurora.global_knowledge_discovery import load_global_catalog
from aurora.source_query_planner import (
    load_query_profiles, validate_query_profiles, build_source_query_tasks,
)
from aurora.subject_ontology import load_ontology


def test_profiles_match_registered_sources():
    catalog = load_global_catalog()
    profiles = load_query_profiles()
    validate_query_profiles(profiles, catalog)
    assert len(profiles["profiles"]) >= 20


def test_query_tasks_cover_non_certified_pathways_without_fetching():
    plan = build_source_query_tasks(
        load_ontology(), load_global_catalog(), load_query_profiles(),
        subject_ids=["trades"], learning_pathways=["informal"],
    )
    assert plan["query_task_count"] > 0
    assert plan["formal_and_non_certified_learning_included"] is True
    assert all(task["fetch_authorized"] is False for task in plan["tasks"])
    assert all(task["training_approved"] is False for task in plan["tasks"])
    assert all(task["certification_required"] is False for task in plan["tasks"])


def test_multilingual_requests_never_fabricate_translations():
    plan = build_source_query_tasks(
        load_ontology(), load_global_catalog(), load_query_profiles(),
        subject_ids=["science.biology"], learning_pathways=["informal"],
        languages=["en", "yo", "fr"],
    )
    yo_tasks = [task for task in plan["tasks"] if task["query_language"] == "yo"]
    assert yo_tasks
    assert all(task["localization_required"] is True for task in yo_tasks)
    assert all(task["translation_performed"] is False for task in yo_tasks)


def test_localized_subject_labels_are_preferred_when_present():
    ontology = load_ontology()
    subject = next(row for row in ontology["subjects"] if row["id"] == "science.biology")
    subject["localized_labels"] = {"fr": "biologie"}
    subject["localized_aliases"] = {"fr": ["sciences de la vie"]}
    plan = build_source_query_tasks(
        {"version": "test", "subjects": [subject]}, load_global_catalog(),
        load_query_profiles(), subject_ids=["science.biology"],
        learning_pathways=["informal"], languages=["fr"],
    )
    assert all(task["query_terms"] == ["biologie", "sciences de la vie"] for task in plan["tasks"])
    assert all(task["localization_required"] is False for task in plan["tasks"])


def test_invalid_language_tag_rejected():
    try:
        build_source_query_tasks(
            load_ontology(), load_global_catalog(), load_query_profiles(),
            subject_ids=["science.biology"], languages=["not a language"],
        )
    except ValueError as exc:
        assert "language tag" in str(exc)
    else:
        raise AssertionError("invalid language tag accepted")


def test_unverified_subject_proposals_generate_global_source_queries_without_approval():
    from aurora.global_knowledge_discovery import load_global_catalog
    from aurora.source_query_planner import build_source_query_tasks, load_query_profiles
    from aurora.subject_ontology import load_ontology

    plan = build_source_query_tasks(
        load_ontology(),
        load_global_catalog(),
        load_query_profiles(),
        subject_ids=[],
        subject_proposals=[{
            "proposal_id": "proposal.community-seed-saving",
            "label": "Community seed saving",
            "status": "proposed_unverified",
        }],
        learning_pathways=["formal", "informal", "community_transmitted"],
        languages=["en"],
        geography="global",
    )
    assert plan["unverified_proposal_count"] == 1
    assert plan["query_task_count"] > 0
    assert all(row["subject_type"] == "unverified_proposal" for row in plan["tasks"])
    assert all(row["training_approved"] is False for row in plan["tasks"])
    assert all(row["fetch_authorized"] is False for row in plan["tasks"])
    assert any("Community seed saving" in row["query"] for row in plan["tasks"])



def test_openstax_profile_is_registered_for_subject_discovery_and_cc_by_intake():
    profiles = load_query_profiles()
    matches = [row for row in profiles["profiles"] if row["source_id"] == "openstax"]
    assert len(matches) == 1
    assert matches[0]["method"] == "source_native_subject_catalogue"
    assert "CC-BY-4.0" in matches[0]["notes"]
