"""Generate bounded, reviewable experiment plans from measured capability gaps.

Plans are data, not executable code. A separate reviewed runner is required to
execute any training or tool experiment.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


class ExperimentPlanningError(ValueError):
    pass


_HYPOTHESIS_TEMPLATES = (
    {
        "strategy_id": "retrieval_practice",
        "name": "Retrieval-practice intervention",
        "method": "Add short, targeted recall tasks before explanatory tasks, then measure held-out performance.",
        "assumptions": ["The capability can be measured with repeatable held-out tasks."],
        "risks": ["The task may reward memorisation rather than transferable understanding."],
    },
    {
        "strategy_id": "scaffolded_practice",
        "name": "Scaffolded-practice intervention",
        "method": "Introduce progressively harder examples with explicit feedback, then measure the same held-out capability.",
        "assumptions": ["Task difficulty can be ordered consistently."],
        "risks": ["The benefit may depend on task ordering or extra practice exposure."],
    },
    {
        "strategy_id": "contrastive_examples",
        "name": "Contrastive-example intervention",
        "method": "Train or practise with paired positive and negative examples, then evaluate on unseen cases.",
        "assumptions": ["Reliable contrastive examples can be prepared."],
        "risks": ["Poorly designed negative examples may teach misleading shortcuts."],
    },
)


def generate_experiment_plan(
    gaps: list[dict[str, Any]],
    *,
    max_experiments: int = 6,
    max_steps_per_experiment: int = 100,
    minimum_samples: int = 20,
    seed: int = 17,
) -> dict[str, Any]:
    """Create deterministic A/B experiment specifications under explicit budgets."""
    if not isinstance(gaps, list):
        raise ExperimentPlanningError("gaps must be a list.")
    if max_experiments < 1 or max_steps_per_experiment < 1 or minimum_samples < 2:
        raise ExperimentPlanningError("Budgets must be positive and minimum_samples must be at least 2.")
    if not isinstance(seed, int):
        raise ExperimentPlanningError("seed must be an integer.")

    experiments = []
    seen_capabilities = set()
    for gap in gaps:
        if not isinstance(gap, dict):
            raise ExperimentPlanningError("Each capability gap must be an object.")
        capability = gap.get("capability")
        rate = gap.get("failure_rate")
        if not isinstance(capability, str) or not capability.strip():
            raise ExperimentPlanningError("Each gap needs a non-empty capability.")
        if capability in seen_capabilities:
            continue
        if not isinstance(rate, (int, float)) or not 0 <= float(rate) <= 1:
            raise ExperimentPlanningError(f"Gap {capability!r} needs a failure_rate from 0 to 1.")
        seen_capabilities.add(capability)
        for template in _HYPOTHESIS_TEMPLATES:
            if len(experiments) >= max_experiments:
                break
            body = {
                "capability": capability,
                "hypothesis": f"{template['name']} may improve {capability}.",
                "strategy": template,
                "design": {
                    "type": "controlled_ab_comparison",
                    "baseline": "Current AURORA system with no intervention",
                    "candidate": template["method"],
                    "primary_metric": "success_rate",
                    "higher_is_better": True,
                    "minimum_samples_per_arm": minimum_samples,
                    "same_held_out_tasks_for_both_arms": True,
                    "change_one_factor_at_a_time": True,
                },
                "resource_budget": {
                    "maximum_training_steps": max_steps_per_experiment,
                    "seed": seed + len(experiments),
                    "requires_operator_approval": True,
                },
                "observed_failure_rate": float(rate),
                "status": "proposed_not_executed",
                "required_checks": [
                    "Use a rights-cleared, versioned training/practice dataset if training is involved.",
                    "Keep validation and test data separate from training.",
                    "Record model checkpoint, code version, configuration and dataset hashes.",
                    "Compare baseline and candidate on identical held-out tasks.",
                    "Inspect error categories and regressions before interpreting the metric.",
                ],
            }
            canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            body["experiment_id"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
            experiments.append(body)
        if len(experiments) >= max_experiments:
            break

    return {
        "schema_version": 1,
        "planner": "aurora_adaptive_experiment_planner_v1",
        "seed": seed,
        "budget": {
            "max_experiments": max_experiments,
            "max_steps_per_experiment": max_steps_per_experiment,
            "minimum_samples_per_arm": minimum_samples,
        },
        "experiments": experiments,
        "summary": {
            "experiment_count": len(experiments),
            "distinct_capability_count": len({item["capability"] for item in experiments}),
            "all_proposed_not_executed": True,
        },
        "execution_authorized": False,
        "training_started": False,
        "checkpoint_promotion_authorized": False,
    }
