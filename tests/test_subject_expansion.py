from aurora.subject_expansion import (
    build_subject_expansion_plan, collect_unmapped_subject_proposals,
)
from aurora.subject_ontology import load_ontology


def test_open_world_expansion_covers_all_axes_and_pathways_without_fetching():
    plan = build_subject_expansion_plan(load_ontology(), max_directions=20000)
    assert plan["canonical_subject_count"] >= 50
    assert len(plan["expansion_axes"]) >= 8
    assert plan["direction_count"] == plan["canonical_subject_count"] * len(plan["expansion_axes"])
    assert all(row["fetch_authorized"] is False for row in plan["directions"])
    assert all(row["training_approved"] is False for row in plan["directions"])
    assert all("informal" in row["learning_pathways"] for row in plan["directions"])


def test_unknown_structured_terms_become_unverified_proposals_with_provenance():
    ontology = load_ontology()
    rows = [
        {"source_id": "community.archive", "url": "https://example.org/a",
         "record_id": "a1", "subject_areas": ["Traditional boatbuilding", "biology"]},
        {"source_id": "open.catalogue", "record_id": "b2",
         "skills": ["Traditional boatbuilding", "Community seed saving"]},
    ]
    proposals = collect_unmapped_subject_proposals(rows, ontology)
    boat = next(row for row in proposals if row["normalized_label"] == "traditional boatbuilding")
    assert boat["evidence_count"] == 2
    assert boat["source_ids"] == ["community.archive", "open.catalogue"]
    assert boat["source_urls"] == ["https://example.org/a"]
    assert boat["canonical_ontology_mutation"] is False
    assert boat["truth_verified"] is False
    assert boat["training_approved"] is False


def test_prose_is_not_mined_as_new_subject_and_known_aliases_are_excluded():
    proposals = collect_unmapped_subject_proposals(
        [{"title": "A new field about many things", "description": "A long explanation",
          "tags": ["biology", "science", "community mapping"]}],
        load_ontology(),
    )
    labels = {row["normalized_label"] for row in proposals}
    assert "biology" not in labels
    assert "a new field about many things" not in labels
    assert "community mapping" in labels


def test_proposal_cap_and_direction_cap_are_enforced():
    ontology = load_ontology()
    proposals = collect_unmapped_subject_proposals(
        [{"tags": [f"field {index}" for index in range(30)]}], ontology, limit=5
    )
    assert len(proposals) <= 5
    plan = build_subject_expansion_plan(ontology, max_directions=7)
    assert plan["direction_count"] == 7
