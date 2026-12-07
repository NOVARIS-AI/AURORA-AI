"""Evidence-aware comparison of discovered Hub models with AURORA's target."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

class ArchitectureEvaluationError(ValueError):
    """Raised for malformed discovery reports or comparison targets."""

FIELD_ALIASES = {
    "hidden_size": ("hidden_size", "d_model"),
    "num_hidden_layers": ("num_hidden_layers", "n_layer", "num_layers"),
    "num_attention_heads": ("num_attention_heads", "n_head"),
    "num_key_value_heads": ("num_key_value_heads", "num_kv_heads"),
    "vocab_size": ("vocab_size",),
    "max_position_embeddings": ("max_position_embeddings", "max_sequence_length"),
}

def _load_json(path: str | Path, label: str) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArchitectureEvaluationError(f"Cannot read {label}: {exc}") from exc
    if not isinstance(data, dict):
        raise ArchitectureEvaluationError(f"{label} must be a JSON object.")
    return data

def _first_present(source: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for key in aliases:
        value = source.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
    return None

def compare_architecture(candidate: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    metadata = candidate.get("architecture_metadata")
    if not isinstance(metadata, dict) or not metadata:
        return {"status":"insufficient_metadata","known_fields":0,"matched_fields":0,
                "mismatched_fields":0,"unknown_fields":list(FIELD_ALIASES),"comparisons":[],
                "interpretation":"No usable structural configuration was returned; inspect the pinned repository config before comparison."}
    comparisons=[]
    for field, aliases in FIELD_ALIASES.items():
        expected=target.get(field)
        if expected is None: continue
        observed=_first_present(metadata,aliases)
        state="unknown" if observed is None else ("match" if observed == expected else "different")
        comparisons.append({"field":field,"aurora_target":expected,"candidate_value":observed,"status":state})
    known=sum(x["status"]!="unknown" for x in comparisons)
    matched=sum(x["status"]=="match" for x in comparisons)
    mismatched=sum(x["status"]=="different" for x in comparisons)
    unknown=[x["field"] for x in comparisons if x["status"]=="unknown"]
    status = (
        "insufficient_metadata" if known == 0
        else "structural_differences_found" if mismatched
        else "structural_alignment" if known == len(comparisons)
        else "partial_structural_alignment"
    )
    return {"status":status,"known_fields":known,"matched_fields":matched,"mismatched_fields":mismatched,
            "unknown_fields":unknown,"comparisons":comparisons,
            "interpretation":"Structural metadata only; this is not a benchmark, quality score, compatibility guarantee or adoption decision."}

def build_architecture_evaluation(discovery_report_path: str | Path,target_path: str | Path) -> dict[str, Any]:
    discovery=_load_json(discovery_report_path,"discovery report")
    target_doc=_load_json(target_path,"architecture target")
    candidates=discovery.get("candidates")
    target=target_doc.get("architecture")
    if not isinstance(candidates,list) or not isinstance(target,dict):
        raise ArchitectureEvaluationError("Discovery candidates and target architecture are required.")
    evaluations=[]
    for candidate in candidates:
        if not isinstance(candidate,dict): continue
        evaluations.append({
            "repo_id":candidate.get("repo_id"),"revision":candidate.get("revision"),
            "repository_url":candidate.get("repository_url"),"lane":candidate.get("lane"),
            "pipeline_tag":candidate.get("pipeline_tag"),"license_claim":candidate.get("license_claim"),
            "license_review_status":candidate.get("license_review_status","unknown"),
            "candidate_status":"research_candidate_pending_review",
            "architecture_comparison":compare_architecture(candidate,target),
            "next_review_actions":[
                "inspect the exact pinned model card and repository config",
                "review checkpoint license and additional terms independently",
                "inspect implementation and dependency security",
                "run matched task-specific quality and resource benchmarks before considering reuse"
            ],
            "checkpoint_downloaded":False,"adopted_by_aurora":False,"training_eligible":False
        })
    return {"schema_version":1,"report_type":"aurora_huggingface_architecture_comparison",
            "target_id":target_doc.get("target_id"),"target_status":target_doc.get("target_status"),
            "candidate_count":len(evaluations),"evaluations":evaluations,
            "summary":{
                "insufficient_metadata":sum(x["architecture_comparison"]["status"]=="insufficient_metadata" for x in evaluations),
                "partial_structural_alignment":sum(x["architecture_comparison"]["status"]=="partial_structural_alignment" for x in evaluations),
                "structural_differences_found":sum(x["architecture_comparison"]["status"]=="structural_differences_found" for x in evaluations)},
            "execution_and_approval":{"checkpoint_files_downloaded":False,"inference_executed":False,
                "benchmarks_executed":False,"models_adopted":False,"aurora_weights_changed":False,"training_authorized":False}}

def write_architecture_evaluation(report: dict[str, Any],output_path: str | Path) -> None:
    output=Path(output_path); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
