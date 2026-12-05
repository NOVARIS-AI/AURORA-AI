"""Coordinate capability discovery, strategy proposals and experiment review."""
from __future__ import annotations

from typing import Any

from aurora.capability_discovery import discover_capability_gaps
from aurora.experiment_engine import compare_experiment
from aurora.learning_strategy import LearningStrategy, propose_strategy
from aurora.self_improvement import create_improvement_proposal


def run_adaptive_review(
    evaluations: list[dict[str, Any]],
    *,
    minimum_observations: int = 1,
    failure_threshold: float = 0.5,
) -> dict[str, Any]:
    """Turn measured evaluation failures into reviewable research proposals."""
    gaps = discover_capability_gaps(
        evaluations,
        minimum_observations=minimum_observations,
        failure_threshold=failure_threshold,
    )
    proposals = [
        create_improvement_proposal(
            title=f"Investigate capability gap: {gap['capability']}",
            hypothesis=f"A targeted learning experiment may improve {gap['capability']}.",
            target_component="learning_pipeline",
            expected_metric="success_rate",
            validation_plan=[
                "Define an independent held-out task set.",
                "Record a baseline before changing the system.",
                "Change one factor at a time.",
                "Compare candidate and baseline and inspect regressions.",
            ],
            risks=["The observed failures may reflect task difficulty or evaluation noise."],
        )
        for gap in gaps
    ]
    return {
        "schema_version": 1,
        "engine": "aurora_adaptive_intelligence_algorithm_v1",
        "observed_capability_gaps": gaps,
        "improvement_proposals": proposals,
        "strategy_generation": "open_description_proposals_supported; generated strategies are not executable",
        "automatic_training": False,
        "automatic_code_modification": False,
        "automatic_checkpoint_promotion": False,
    }


__all__ = [
    "LearningStrategy",
    "compare_experiment",
    "discover_capability_gaps",
    "propose_strategy",
    "run_adaptive_review",
]
