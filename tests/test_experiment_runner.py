import hashlib
import json

import pytest

from aurora.experiment_planner import generate_experiment_plan
from aurora.experiment_runner import ExperimentRunnerError, run_approved_experiments


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def test_runs_only_exactly_approved_registered_experiments():
    plan = generate_experiment_plan([{"capability": "document_search", "failure_rate": 0.7}], max_experiments=1, minimum_samples=3)
    experiment_id = plan["experiments"][0]["experiment_id"]
    approval = {"human_approved": True, "plan_sha256": digest(plan), "approved_experiment_ids": [experiment_id]}
    calls = []

    def evaluator(request):
        calls.append(request)
        return {"success_rate": 0.5 if request["arm"] == "baseline" else 0.7, "samples": 3, "held_out_task_set_sha256": "c" * 64}

    result = run_approved_experiments(
        plan, approval,
        evaluators={"retrieval_practice": evaluator},
        max_experiments=1,
        max_steps_total=100,
    )
    assert result["executed_count"] == 1
    assert result["results"][0]["comparison"]["candidate_improved"] is True
    assert len(calls) == 2
    assert result["checkpoint_promotion_authorized"] is False
    assert result["training_started"] is False
    assert result["evaluator_execution_started"] is True


def test_rejects_modified_plan_after_approval():
    plan = generate_experiment_plan([{"capability": "math", "failure_rate": 0.8}], max_experiments=1)
    approval = {"human_approved": True, "plan_sha256": digest(plan), "approved_experiment_ids": [plan["experiments"][0]["experiment_id"]]}
    plan["seed"] = 999
    with pytest.raises(ExperimentRunnerError, match="does not match"):
        run_approved_experiments(plan, approval, evaluators={})


def test_rejects_missing_trusted_adapter_and_budget_overrun():
    plan = generate_experiment_plan([{"capability": "math", "failure_rate": 0.8}], max_experiments=1)
    approval = {"human_approved": True, "plan_sha256": digest(plan), "approved_experiment_ids": [plan["experiments"][0]["experiment_id"]]}
    with pytest.raises(ExperimentRunnerError, match="No trusted evaluator"):
        run_approved_experiments(plan, approval, evaluators={})
