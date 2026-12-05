import pytest

from aurora.experiment_planner import ExperimentPlanningError, generate_experiment_plan


def test_generates_competing_bounded_experiments_from_observed_gap():
    result = generate_experiment_plan(
        [{"capability": "document_search", "failure_rate": 0.75}],
        max_experiments=2,
        max_steps_per_experiment=50,
        minimum_samples=12,
        seed=4,
    )
    assert result["summary"]["experiment_count"] == 2
    assert len({x["strategy"]["strategy_id"] for x in result["experiments"]}) == 2
    assert all(x["status"] == "proposed_not_executed" for x in result["experiments"])
    assert all(x["resource_budget"]["maximum_training_steps"] == 50 for x in result["experiments"])
    assert result["execution_authorized"] is False


def test_plan_is_deterministic_for_same_inputs():
    gaps = [{"capability": "reasoning", "failure_rate": 0.6}]
    assert generate_experiment_plan(gaps) == generate_experiment_plan(gaps)


def test_respects_global_budget_across_multiple_gaps():
    result = generate_experiment_plan(
        [
            {"capability": "math", "failure_rate": 0.8},
            {"capability": "science", "failure_rate": 0.7},
        ],
        max_experiments=4,
    )
    assert result["summary"]["experiment_count"] == 4
    assert result["summary"]["distinct_capability_count"] == 2


def test_rejects_invalid_gap_and_budgets():
    with pytest.raises(ExperimentPlanningError):
        generate_experiment_plan([{"capability": "math", "failure_rate": 1.2}])
    with pytest.raises(ExperimentPlanningError):
        generate_experiment_plan([], minimum_samples=1)
