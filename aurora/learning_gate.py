"""Universal AAIA intake gate for every proposed source of learning.

This gate creates auditable decisions using machine-checkable evidence. It does not independently establish truth, copyright ownership, safety, or legal permission. No human review is required in the normal automated pipeline.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

ALLOWED_KINDS = {
    "traditional_training_data",
    "software_capability",
    "tool_trace",
    "experiment_result",
    "knowledge_candidate",
    "human_feedback",
}


class LearningGateError(ValueError):
    pass


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def assess_learning_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Assess one candidate. Missing evidence always blocks entry into AURORA."""
    if not isinstance(candidate, dict):
        raise LearningGateError("Each candidate must be an object.")
    candidate_id = candidate.get("candidate_id")
    kind = candidate.get("kind")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise LearningGateError("candidate_id must be a non-empty string.")
    if kind not in ALLOWED_KINDS:
        raise LearningGateError(f"kind must be one of: {', '.join(sorted(ALLOWED_KINDS))}.")
    evidence = candidate.get("evidence", {})
    if not isinstance(evidence, dict):
        raise LearningGateError("evidence must be an object.")

    required = {
        "source_and_version": "source/version is recorded",
        "content_sha256": "content hash is recorded",
        "provenance": "provenance is documented",
        "permission_basis": "rights/permission basis is documented",
        "privacy_review": "privacy review passed",
        "safety_review": "safety review passed",
        "quality_review": "quality review passed",
        "evaluation_plan": "independent evaluation plan exists",
    }
    missing = []
    failed = []
    for key, description in required.items():
        value = evidence.get(key)
        if key == "content_sha256":
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
                missing.append(description)
        elif key in {"privacy_review", "safety_review", "quality_review"}:
            if value != "passed":
                failed.append(description)
        elif not isinstance(value, str) or not value.strip() or value.strip().lower() in {"unknown", "unspecified", "pending", "none"}:
            missing.append(description)

    if kind in {"software_capability", "tool_trace"}:
        if not isinstance(evidence.get("test_report_sha256"), str) or len(evidence["test_report_sha256"]) != 64:
            missing.append("automated test report hash is recorded")
        if evidence.get("least_privilege_review") != "passed":
            failed.append("least-privilege/security review passed")
    if kind == "experiment_result":
        if evidence.get("held_out_evaluation") != "passed":
            failed.append("held-out evaluation passed")
        if evidence.get("regression_review") != "passed":
            failed.append("regression review passed")

    approved = not missing and not failed
    decision = {
        "candidate_id": candidate_id,
        "kind": kind,
        "content_sha256": evidence.get("content_sha256"),
        "test_report_sha256": evidence.get("test_report_sha256"),
        "decision": "approved_for_learning" if approved else "blocked_pending_automated_checks",
        "missing_evidence": missing,
        "failed_checks": failed,
        "candidate_sha256": _digest(candidate),
        "may_enter_training_data": approved,
        "may_enter_software_capability_registry": approved and kind in {"software_capability", "tool_trace"},
        "may_change_model_weights": False,
        "requires_separate_training_run": True,
    }
    return decision


def build_learning_gate_report(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply AAIA to every candidate; one bad item cannot be silently skipped."""
    if not isinstance(candidates, list):
        raise LearningGateError("candidates must be a list.")
    decisions = [assess_learning_candidate(item) for item in candidates]
    return {
        "schema_version": 1,
        "algorithm": "AURORA_AAIA_UNIVERSAL_INTAKE_V1",
        "candidate_count": len(decisions),
        "approved_count": sum(item["decision"] == "approved_for_learning" for item in decisions),
        "blocked_count": sum(item["decision"] != "approved_for_learning" for item in decisions),
        "all_candidates_assessed": True,
        "decisions": decisions,
        "training_started": False,
        "weights_changed": False,
        "note": "Approval means eligible for a separately controlled learning pipeline after machine-checkable rights, provenance, privacy, safety, quality and evaluation evidence passes; it is not proof that claims are true. Human review is not a required stage."
    }



def verify_learning_gate_approval(
    report_path: str,
    *,
    kind: str,
    content_sha256: str,
) -> dict[str, Any]:
    """Require an approved AAIA receipt for the exact training-data bytes."""
    try:
        report = json.loads(open(report_path, encoding="utf-8").read())
    except (OSError, json.JSONDecodeError) as exc:
        raise LearningGateError(f"Cannot read AAIA learning-gate report: {exc}") from exc
    if not isinstance(report, dict) or report.get("algorithm") != "AURORA_AAIA_UNIVERSAL_INTAKE_V1":
        raise LearningGateError("Missing or unsupported AAIA learning-gate report.")
    matches = [
        item for item in report.get("decisions", [])
        if isinstance(item, dict)
        and item.get("kind") == kind
        and item.get("content_sha256") == content_sha256
        and item.get("decision") == "approved_for_learning"
        and item.get("may_enter_training_data") is True
    ]
    if len(matches) != 1:
        raise LearningGateError(
            f"AAIA has not approved exactly one {kind} candidate matching this file's SHA-256."
        )
    return matches[0]
