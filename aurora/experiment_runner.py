"""Approval-gated runner for AAIA experiment plans.

Only explicitly registered Python evaluator callbacks can run. Plan text is never
executed as code, and this module never promotes checkpoints or changes weights
unless a caller-supplied evaluator itself performs a separately approved run.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from aurora.experiment_engine import compare_experiment


class ExperimentRunnerError(ValueError):
    pass


Evaluator = Callable[[dict[str, Any]], dict[str, Any]]


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def run_approved_experiments(
    plan: dict[str, Any],
    approval: dict[str, Any],
    *,
    evaluators: dict[str, Evaluator],
    max_experiments: int = 3,
    max_steps_total: int = 300,
) -> dict[str, Any]:
    """Run approved experiments through trusted, pre-registered evaluator callbacks."""
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ExperimentRunnerError("Unsupported experiment plan.")
    experiments = plan.get("experiments")
    if not isinstance(experiments, list):
        raise ExperimentRunnerError("Plan experiments must be a list.")
    if not isinstance(approval, dict):
        raise ExperimentRunnerError("An explicit approval manifest is required.")
    if approval.get("human_approved") is not True:
        raise ExperimentRunnerError("A human-approved execution manifest is required.")
    if approval.get("plan_sha256") != _canonical_hash(plan):
        raise ExperimentRunnerError("Approval manifest does not match this exact plan.")
    approved_ids = approval.get("approved_experiment_ids")
    if not isinstance(approved_ids, list) or not approved_ids:
        raise ExperimentRunnerError("No experiment IDs were explicitly approved.")
    if max_experiments < 1 or max_steps_total < 1:
        raise ExperimentRunnerError("Execution budgets must be positive.")
    if len(approved_ids) > max_experiments:
        raise ExperimentRunnerError("Approved experiment count exceeds runner budget.")
    if len(set(approved_ids)) != len(approved_ids):
        raise ExperimentRunnerError("Approval manifest contains duplicate experiment IDs.")

    by_id = {item.get("experiment_id"): item for item in experiments if isinstance(item, dict)}
    if len(by_id) != len(experiments):
        raise ExperimentRunnerError("Plan contains malformed or duplicate experiment IDs.")
    total_steps = 0
    results = []
    for experiment_id in approved_ids:
        experiment = by_id.get(experiment_id)
        if experiment is None or experiment.get("status") != "proposed_not_executed":
            raise ExperimentRunnerError(f"Experiment {experiment_id!r} is not an executable proposal.")
        strategy_id = experiment.get("strategy", {}).get("strategy_id")
        evaluator = evaluators.get(strategy_id)
        if not callable(evaluator):
            raise ExperimentRunnerError(f"No trusted evaluator is registered for {strategy_id!r}.")
        budget = experiment.get("resource_budget", {})
        steps = budget.get("maximum_training_steps")
        samples = experiment.get("design", {}).get("minimum_samples_per_arm")
        seed = budget.get("seed")
        if not isinstance(steps, int) or steps < 1 or not isinstance(samples, int) or samples < 2 or not isinstance(seed, int):
            raise ExperimentRunnerError("Experiment resource budget or sample requirement is invalid.")
        total_steps += steps
        if total_steps > max_steps_total:
            raise ExperimentRunnerError("Total training-step budget exceeded.")

        arm_results = {}
        for arm in ("baseline", "candidate"):
            request = {
                "experiment_id": experiment_id,
                "capability": experiment.get("capability"),
                "arm": arm,
                "seed": seed,
                "minimum_samples": samples,
                "maximum_training_steps": steps if arm == "candidate" else 0,
                "strategy": experiment.get("strategy") if arm == "candidate" else None,
                "same_held_out_tasks_required": True,
            }
            measured = evaluator(request)
            if not isinstance(measured, dict):
                raise ExperimentRunnerError("Evaluator must return a metrics object.")
            arm_results[arm] = measured

        baseline_task_hash = arm_results["baseline"].get("held_out_task_set_sha256")
        candidate_task_hash = arm_results["candidate"].get("held_out_task_set_sha256")
        if (
            not isinstance(baseline_task_hash, str)
            or len(baseline_task_hash) != 64
            or baseline_task_hash != candidate_task_hash
        ):
            raise ExperimentRunnerError("Both experiment arms must prove use of the same held-out task-set SHA-256.")
        comparison = compare_experiment(
            arm_results["baseline"],
            arm_results["candidate"],
            metric=experiment["design"]["primary_metric"],
            higher_is_better=experiment["design"]["higher_is_better"],
            minimum_samples=samples,
        )
        results.append({
            "experiment_id": experiment_id,
            "strategy_id": strategy_id,
            "status": "executed",
            "baseline": arm_results["baseline"],
            "candidate": arm_results["candidate"],
            "comparison": comparison,
            "promotion_authorized": False,
            "candidate_training_performed": arm_results["candidate"].get("training_performed") is True,
        })

    return {
        "schema_version": 1,
        "runner": "aurora_approved_experiment_runner_v1",
        "plan_sha256": _canonical_hash(plan),
        "approval_sha256": _canonical_hash(approval),
        "status": "completed" if results else "not_started",
        "executed_count": len(results),
        "total_candidate_training_steps_budgeted": total_steps,
        "results": results,
        "evaluator_execution_started": bool(results),
        "training_started": any(item["candidate_training_performed"] for item in results),
        "checkpoint_promotion_authorized": False,
        "note": "Results are evidence for AAIA review only. A separate human-reviewed promotion and training-data intake decision is required.",
    }
