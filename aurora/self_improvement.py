"""Safe proposal layer for improving AURORA's own algorithms.

This module records hypotheses. It never edits files, executes generated code,
changes policies, launches training, or promotes checkpoints.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


class ImprovementProposalError(ValueError):
    pass


def create_improvement_proposal(
    *,
    title: str,
    hypothesis: str,
    target_component: str,
    expected_metric: str,
    validation_plan: list[str],
    risks: list[str] | None = None,
) -> dict[str, Any]:
    fields = {
        "title": title,
        "hypothesis": hypothesis,
        "target_component": target_component,
        "expected_metric": expected_metric,
    }
    if any(not isinstance(value, str) or not value.strip() for value in fields.values()):
        raise ImprovementProposalError("All proposal text fields must be non-empty strings.")
    if not isinstance(validation_plan, list) or not validation_plan or any(
        not isinstance(item, str) or not item.strip() for item in validation_plan
    ):
        raise ImprovementProposalError("validation_plan must be a non-empty list of steps.")
    risks = risks or []
    if not isinstance(risks, list) or any(not isinstance(item, str) for item in risks):
        raise ImprovementProposalError("risks must be a list of strings.")
    body = {
        **fields,
        "validation_plan": validation_plan,
        "risks": risks,
        "status": "proposed",
        "requires_human_review": True,
        "automatic_code_execution": False,
        "automatic_policy_change": False,
        "automatic_checkpoint_promotion": False,
    }
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    body["proposal_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return body
