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

def compare_benchmark_records(records: list[dict[str, Any]], suites: dict[str, Any]) -> list[dict[str, Any]]:
    """Produce metric-by-metric winners only inside strictly matched evidence groups."""
    suite_map={x.get("suite_id"):x for x in suites.get("suites",[]) if isinstance(x,dict)}
    groups: dict[tuple[str,...],list[dict[str,Any]]]={}
    for record in records:
        validation=validate_benchmark_evidence(record,suites)
        if not validation["comparable"]:
            continue
        key=tuple(record[name] for name in ("suite_id","dataset_id","dataset_revision","dataset_split","hardware","software_environment"))
        groups.setdefault(key,[]).append(record)
    comparisons=[]
    for key,items in groups.items():
        if len(items)<2:
            continue
        suite=suite_map[key[0]]
        metric_winners={}
        for spec in suite.get("metrics",[]):
            name=spec["name"]
            values=[(item["metrics"][name],item["model_id"],item["model_revision"]) for item in items]
            best=(max if spec["direction"]=="higher" else min)(x[0] for x in values)
            metric_winners[name]={"direction":spec["direction"],"best_value":best,
                "winners":[{"model_id":model,"model_revision":revision} for value,model,revision in values if value==best]}
        comparisons.append({"suite_id":key[0],"dataset_id":key[1],"dataset_revision":key[2],
            "dataset_split":key[3],"hardware":key[4],"software_environment":key[5],
            "models_compared":len(items),"metric_winners":metric_winners,
            "overall_ranking_created":False})
    return comparisons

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
        "result_count":len(validated),"validated_results":validated,\n        "matched_comparisons":compare_benchmark_records(records,suites),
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
