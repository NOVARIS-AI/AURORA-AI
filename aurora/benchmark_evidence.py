"""Validate and compare reproducible benchmark evidence without executing models."""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any

class BenchmarkEvidenceError(ValueError):
    """Raised when benchmark specifications or evidence are invalid."""

def _load(path: str | Path, label: str) -> dict[str, Any]:
    try:
        value=json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as exc:
        raise BenchmarkEvidenceError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(value,dict):
        raise BenchmarkEvidenceError(f"{label} must be a JSON object.")
    return value

def _nonempty(value: Any) -> bool:
    return isinstance(value,str) and bool(value.strip())

def validate_benchmark_evidence(evidence: dict[str, Any], suites: dict[str, Any]) -> dict[str, Any]:
    suite_map={x.get("suite_id"):x for x in suites.get("suites",[]) if isinstance(x,dict)}
    suite_id=evidence.get("suite_id")
    suite=suite_map.get(suite_id)
    if suite is None:
        raise BenchmarkEvidenceError(f"Unknown benchmark suite: {suite_id!r}")
    required=("model_id","model_revision","dataset_id","dataset_revision","dataset_split",
              "hardware","software_environment","run_id")
    missing=[key for key in required if not _nonempty(evidence.get(key))]
    if missing:
        raise BenchmarkEvidenceError("Missing reproducibility fields: "+", ".join(missing))
    count=evidence.get("test_count")
    if not isinstance(count,int) or isinstance(count,bool) or count<=0:
        raise BenchmarkEvidenceError("test_count must be a positive integer.")
    contamination=evidence.get("contamination_review")
    if contamination not in ("passed","reviewed_with_risk","not_reviewed"):
        raise BenchmarkEvidenceError("contamination_review must be passed, reviewed_with_risk, or not_reviewed.")
    metrics=evidence.get("metrics")
    if not isinstance(metrics,dict):
        raise BenchmarkEvidenceError("metrics must be an object.")
    specs={x["name"]:x for x in suite.get("metrics",[])}
    unknown=sorted(set(metrics)-set(specs))
    invalid=[]
    for name,value in metrics.items():
        if not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value):
            invalid.append(name)
    if invalid:
        raise BenchmarkEvidenceError("Metric values must be finite numbers: "+", ".join(invalid))
    missing_metrics=sorted(set(specs)-set(metrics))
    complete=not unknown and not missing_metrics
    return {"suite_id":suite_id,"complete":complete,"missing_metrics":missing_metrics,
            "unknown_metrics":unknown,"metric_count":len(metrics),"required_metric_count":len(specs),
            "comparable":complete and contamination=="passed",
            "comparison_blockers":([] if contamination=="passed" else ["dataset_contamination_review_not_passed"])+
                (["required_metrics_missing_or_unknown"] if not complete else [])}

def build_benchmark_report(evidence_path: str | Path,suites_path: str | Path) -> dict[str, Any]:
    evidence_doc=_load(evidence_path,"benchmark evidence")
    suites=_load(suites_path,"benchmark suites")
    records=evidence_doc.get("results")
    if not isinstance(records,list):
        raise BenchmarkEvidenceError("Evidence file must contain a results array.")
    validated=[]
    for index,item in enumerate(records):
        if not isinstance(item,dict):
            raise BenchmarkEvidenceError(f"Result {index} must be an object.")
        result=validate_benchmark_evidence(item,suites)
        validated.append({"evidence":item,"validation":result})
    return {"schema_version":1,"report_type":"aurora_benchmark_evidence_report",
        "result_count":len(validated),"validated_results":validated,
        "comparison_policy":{"composite_score_created":False,
          "cross_suite_ranking_created":False,
          "pairwise_comparison_only_when_suite_dataset_split_and_hardware_match":True,
          "quality_claims_from_architecture_metadata":False},
        "execution_and_approval":{"models_downloaded":False,"third_party_code_executed":False,
          "inference_executed":False,"remote_jobs_launched":False,"paid_compute_enabled":False,
          "aurora_weights_changed":False,"training_authorized":False}}

def write_benchmark_report(report: dict[str,Any],output_path: str | Path) -> None:
    output=Path(output_path); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
