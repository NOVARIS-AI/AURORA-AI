import json
import pytest
from aurora.benchmark_evidence import BenchmarkEvidenceError,validate_benchmark_evidence,build_benchmark_report,compare_benchmark_records

SUITES={"suites":[{"suite_id":"tiny","metrics":[{"name":"accuracy","direction":"higher"},{"name":"latency_ms","direction":"lower"}]}]}
BASE={"suite_id":"tiny","model_id":"org/model","model_revision":"a"*40,"dataset_id":"org/data",
"dataset_revision":"b"*40,"dataset_split":"test","hardware":"CPU model X / 16GB RAM",
"software_environment":"Python 3.11; torch 2.x","run_id":"run-001","test_count":50,
"contamination_review":"passed","metrics":{"accuracy":0.8,"latency_ms":12.5}}

def test_complete_evidence_is_comparable_only_with_contamination_review_passed():
    result=validate_benchmark_evidence(BASE,SUITES)
    assert result["complete"] is True and result["comparable"] is True

def test_missing_metric_is_incomplete_not_a_zero_score():
    item={**BASE,"metrics":{"accuracy":0.8}}
    result=validate_benchmark_evidence(item,SUITES)
    assert result["complete"] is False and result["missing_metrics"]==["latency_ms"]
    assert result["comparable"] is False

def test_contamination_risk_blocks_comparison():
    result=validate_benchmark_evidence({**BASE,"contamination_review":"reviewed_with_risk"},SUITES)
    assert result["complete"] is True and result["comparable"] is False

@pytest.mark.parametrize("value",[True,float("nan"),float("inf"),"0.8",None])
def test_non_finite_or_non_numeric_metric_rejected(value):
    with pytest.raises(BenchmarkEvidenceError):
        validate_benchmark_evidence({**BASE,"metrics":{"accuracy":value,"latency_ms":1}},SUITES)

def test_missing_provenance_rejected():
    with pytest.raises(BenchmarkEvidenceError):
        validate_benchmark_evidence({**BASE,"dataset_revision":""},SUITES)

def test_unknown_suite_rejected():
    with pytest.raises(BenchmarkEvidenceError):
        validate_benchmark_evidence({**BASE,"suite_id":"made_up"},SUITES)

def test_report_never_executes_or_authorizes_training(tmp_path):
    evidence=tmp_path/"evidence.json"
    evidence.write_text(json.dumps({"results":[BASE]}),encoding="utf-8")
    suites=tmp_path/"suites.json"
    suites.write_text(json.dumps(SUITES),encoding="utf-8")
    report=build_benchmark_report(evidence,suites)
    assert report["result_count"]==1
    assert report["execution_and_approval"]["inference_executed"] is False
    assert report["execution_and_approval"]["training_authorized"] is False

def test_matched_comparison_reports_metric_winners_without_overall_score():
    other={**BASE,"model_id":"org/model-b","model_revision":"c"*40,
        "metrics":{"accuracy":0.9,"latency_ms":15.0}}
    result=compare_benchmark_records([BASE,other],SUITES)
    assert len(result)==1
    assert result[0]["metric_winners"]["accuracy"]["winners"][0]["model_id"]=="org/model-b"
    assert result[0]["metric_winners"]["latency_ms"]["winners"][0]["model_id"]=="org/model"
    assert result[0]["overall_ranking_created"] is False

def test_records_with_different_dataset_or_hardware_are_not_compared():
    other={**BASE,"model_id":"org/model-b","model_revision":"c"*40,"dataset_revision":"d"*40}
    assert compare_benchmark_records([BASE,other],SUITES)==[]

def test_incomplete_or_contaminated_records_are_excluded_from_comparison():
    other={**BASE,"model_id":"org/model-b","model_revision":"c"*40,
        "contamination_review":"not_reviewed"}
    assert compare_benchmark_records([BASE,other],SUITES)==[]
