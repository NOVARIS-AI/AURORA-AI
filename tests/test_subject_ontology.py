import copy
import json
from pathlib import Path

import pytest

from aurora.subject_ontology import coverage_gaps, find_subject, infer_subject_ids, load_ontology, validate_ontology


def test_repository_ontology_loads_and_covers_multiple_learning_paths():
    ontology = load_ontology()
    ids = {row["id"] for row in ontology["subjects"]}
    assert len(ids) >= 50
    assert {"science.biology", "computing.ai", "trades.welding", "local.knowledge",
            "interdisciplinary.bioinformatics"} <= ids
    assert find_subject("SLT", ontology) == []  # aliases are explicit, not guessed
    assert find_subject("biology", ontology)[0]["id"] == "science.biology"


def test_coverage_gaps_returns_uncovered_branches_and_rejects_unknown_ids():
    ontology = load_ontology()
    gaps = coverage_gaps({"science.biology"}, ontology, limit=10)
    assert all(row["subject_id"] != "science.biology" for row in gaps)
    with pytest.raises(ValueError, match="unknown covered"):
        coverage_gaps({"not.a.subject"}, ontology)


def test_duplicate_ids_missing_parents_and_cycles_are_rejected():
    ontology = load_ontology()
    duplicate = copy.deepcopy(ontology)
    duplicate["subjects"].append(copy.deepcopy(duplicate["subjects"][1]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_ontology(duplicate)
    missing = copy.deepcopy(ontology)
    missing["subjects"][1]["parent_id"] = "missing.parent"
    with pytest.raises(ValueError, match="missing parent"):
        validate_ontology(missing)
    cycle = copy.deepcopy(ontology)
    cycle["subjects"][0]["parent_id"] = "language.literacy"
    with pytest.raises(ValueError, match="cycle"):
        validate_ontology(cycle)


def test_invalid_curriculum_crosswalk_and_relationship_edges_are_rejected():
    ontology = load_ontology()
    bad_crosswalk = copy.deepcopy(ontology)
    bad_crosswalk["curriculum_crosswalks"] = [
        {"subject_id": "science.biology", "framework_id": "not.registered"}
    ]
    with pytest.raises(ValueError, match="framework"):
        validate_ontology(bad_crosswalk)
    bad_edge = copy.deepcopy(ontology)
    bad_edge["relationships"] = [
        {"from_id": "science.biology", "to_id": "science.chemistry", "type": "magic"}
    ]
    with pytest.raises(ValueError, match="undeclared"):
        validate_ontology(bad_edge)


def test_ontology_is_metadata_not_permission_or_training_approval():
    ontology = load_ontology()
    policy = ontology["source_policy"]
    assert policy["taxonomy_metadata_is_not_training_text"] is True
    assert policy["public_access_does_not_imply_training_permission"] is True



def test_subject_inference_uses_exact_aliases_and_marks_tags_unverified():
    ontology = load_ontology()
    matches = infer_subject_ids({
        "title": "Introduction to biology and chemistry",
        "description": "A study of cell biology and organic chemistry"
    }, ontology)
    ids = {row["subject_id"] for row in matches}
    assert "science.biology" in ids
    assert "science.chemistry" in ids
    assert all(row["verified"] is False for row in matches)
    assert infer_subject_ids({"title": "biologicalish unrelated text"}, ontology) == []
