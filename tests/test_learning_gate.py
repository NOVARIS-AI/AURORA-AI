import pytest

from aurora.learning_gate import LearningGateError, assess_learning_candidate, build_learning_gate_report, verify_learning_gate_approval


def complete_candidate(kind="traditional_training_data"):
    evidence = {
        "source_and_version": "original contributor text v1",
        "content_sha256": "a" * 64,
        "provenance": "author and creation date recorded",
        "permission_basis": "written permission on file",
        "privacy_review": "passed",
        "safety_review": "passed",
        "quality_review": "passed",
        "human_review": "approved",
        "evaluation_plan": "held-out test set v1",
    }
    if kind in {"software_capability", "tool_trace"}:
        evidence.update(test_report_sha256="b" * 64, least_privilege_review="passed")
    if kind == "experiment_result":
        evidence.update(held_out_evaluation="passed", regression_review="passed")
    return {"candidate_id": "candidate-1", "kind": kind, "evidence": evidence}


def test_complete_candidate_is_eligible_but_does_not_change_weights():
    result = assess_learning_candidate(complete_candidate())
    assert result["decision"] == "approved_for_learning"
    assert result["may_enter_training_data"] is True
    assert result["may_change_model_weights"] is False


@pytest.mark.parametrize("kind", ["software_capability", "tool_trace"])
def test_software_must_pass_tests_and_security_review(kind):
    candidate = complete_candidate(kind)
    candidate["evidence"]["least_privilege_review"] = "pending"
    result = assess_learning_candidate(candidate)
    assert result["decision"] == "blocked_pending_review"
    assert result["may_enter_software_capability_registry"] is False


def test_every_candidate_is_reported_and_blocked_items_are_not_skipped():
    report = build_learning_gate_report([complete_candidate(), {"candidate_id": "raw", "kind": "knowledge_candidate"}])
    assert report["candidate_count"] == 2
    assert report["approved_count"] == 1
    assert report["blocked_count"] == 1
    assert report["all_candidates_assessed"] is True


def test_unknown_kind_is_rejected():
    with pytest.raises(LearningGateError):
        assess_learning_candidate({"candidate_id": "x", "kind": "anything", "evidence": {}})



def test_training_receipt_is_bound_to_exact_content_hash(tmp_path):
    candidate = complete_candidate()
    report = build_learning_gate_report([candidate])
    path = tmp_path / "gate.json"
    import json
    path.write_text(json.dumps(report), encoding="utf-8")
    receipt = verify_learning_gate_approval(
        str(path),
        kind="traditional_training_data",
        content_sha256="a" * 64,
    )
    assert receipt["decision"] == "approved_for_learning"
    with pytest.raises(LearningGateError, match="has not approved"):
        verify_learning_gate_approval(
            str(path),
            kind="traditional_training_data",
            content_sha256="b" * 64,
        )
