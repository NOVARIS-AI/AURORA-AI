import pytest

from aurora.adaptive_engine import run_adaptive_review
from aurora.capability_discovery import CapabilityDiscoveryError, discover_capability_gaps
from aurora.experiment_engine import ExperimentError, compare_experiment
from aurora.learning_strategy import LearningStrategy, StrategyError, propose_strategy, select_strategy
from aurora.self_improvement import create_improvement_proposal


def test_strategy_proposals_accept_novel_descriptions_without_execution():
    strategy = propose_strategy({
        "strategy_id": "novel-01",
        "name": "Interleaved retrieval practice",
        "method": "Alternate retrieval questions with explanation tasks",
        "objective": "Improve evidence-grounded recall",
        "assumptions": ["The held-out tasks measure recall"],
    })
    assert strategy.status == "proposal"
    assert strategy.to_dict()["assumptions"] == ["The held-out tasks measure recall"]


def test_strategy_proposal_rejects_unknown_fields_and_bad_lists():
    with pytest.raises(StrategyError):
        propose_strategy({"strategy_id": "x", "name": "x", "method": "x", "objective": "x", "run": "unsafe"})
    with pytest.raises(StrategyError):
        propose_strategy({"strategy_id": "x", "name": "x", "method": "x", "objective": "x", "risks": "not a list"})


def test_select_strategy_requires_implemented_and_measured_strategy():
    first = LearningStrategy("a", "A", "method", "objective", status="implemented")
    proposed = LearningStrategy("b", "B", "method", "objective")
    selected = select_strategy(
        [first, proposed],
        {"a": {"score": 0.7}, "b": {"score": 1.0}},
        metric="score",
    )
    assert selected.strategy_id == "a"
    with pytest.raises(StrategyError):
        select_strategy([proposed], {"b": {"score": 1.0}}, metric="score")


def test_experiment_comparison_reports_delta_but_never_promotes():
    result = compare_experiment(
        {"score": 0.6, "samples": 20},
        {"score": 0.8, "samples": 20},
        metric="score",
    )
    assert result["candidate_improved"] is True
    assert result["promotion_authorized"] is False


def test_experiment_rejects_too_few_samples_and_non_finite_values():
    with pytest.raises(ExperimentError):
        compare_experiment({"score": 0.5, "samples": 2}, {"score": 0.7, "samples": 1}, metric="score", minimum_samples=2)
    with pytest.raises(ExperimentError):
        compare_experiment({"score": float("nan"), "samples": 2}, {"score": 0.7, "samples": 2}, metric="score")


def test_capability_discovery_ranks_observed_gaps():
    records = [
        {"capability": "math", "success": False},
        {"capability": "math", "success": False},
        {"capability": "research", "success": True},
    ]
    result = discover_capability_gaps(records, failure_threshold=0.5)
    assert [item["capability"] for item in result] == ["math"]
    assert result[0]["failure_rate"] == 1.0


def test_capability_discovery_validates_inputs():
    with pytest.raises(CapabilityDiscoveryError):
        discover_capability_gaps([{"capability": "math", "success": 1}])


def test_improvement_proposal_is_review_gated_and_deterministic():
    kwargs = dict(
        title="Improve retrieval ranking",
        hypothesis="A reranker may improve evidence relevance.",
        target_component="retrieval",
        expected_metric="evidence_recall",
        validation_plan=["Build held-out set", "Compare baseline"],
    )
    first = create_improvement_proposal(**kwargs)
    second = create_improvement_proposal(**kwargs)
    assert first["proposal_id"] == second["proposal_id"]
    assert first["requires_human_review"] is True
    assert first["automatic_code_execution"] is False


def test_adaptive_review_creates_proposals_from_measured_gaps():
    result = run_adaptive_review([
        {"capability": "document_search", "success": False},
        {"capability": "document_search", "success": True},
    ])
    assert len(result["observed_capability_gaps"]) == 1
    assert len(result["improvement_proposals"]) == 1
    assert result["automatic_training"] is False
