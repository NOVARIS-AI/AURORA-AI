"""Conservative metadata triage for discovered dataset candidates.

This is a prioritisation filter, never a rights verifier or training approval gate.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

EXCLUDE_PATTERNS = {
    "evaluation_only": re.compile(r"\b(benchmark|leaderboard|evaluation|evals?|test[-_ ]set)\b", re.I),
    "synthetic_sensitive": re.compile(r"(synthetic.*(sensitive|personal|pii)|sensitive.*synthetic)", re.I),
    "toxicity_specialist": re.compile(r"(toxicity|toxic|detox|hate[-_ ]speech)", re.I),
}
WEAK_SIGNALS = re.compile(r"(unclassified|unknown|toy|demo|example)", re.I)


def triage_candidate(record: dict[str, Any]) -> dict[str, Any]:
    dataset_id = str(record.get("dataset_id", ""))
    tags = record.get("tags", []) if isinstance(record.get("tags"), list) else []
    tasks = record.get("task_categories", []) if isinstance(record.get("task_categories"), list) else []
    modalities = record.get("inferred_modalities", []) if isinstance(record.get("inferred_modalities"), list) else []
    text = " ".join([dataset_id, *map(str, tags), *map(str, tasks)])
    exclusions = [name for name, pattern in EXCLUDE_PATTERNS.items() if pattern.search(text)]
    warnings = []
    if not record.get("revision_or_version") or record.get("revision_or_version") == "unknown":
        warnings.append("revision_not_pinned")
    if not record.get("license_claimed_by_card"):
        warnings.append("dataset_card_license_missing")
    if record.get("metadata_status") != "captured":
        warnings.append("metadata_not_captured")
    if not modalities or "unclassified" in modalities:
        warnings.append("modality_classification_weak")
    if exclusions:
        disposition = "exclude_from_foundation_pretraining"
    elif warnings:
        disposition = "needs_metadata_and_rights_review"
    else:
        disposition = "prioritise_for_rights_review"
    return {
        "dataset_id": dataset_id,
        "dataset_url": record.get("dataset_url"),
        "revision_or_version": record.get("revision_or_version"),
        "modalities": sorted(set(map(str, modalities))),
        "claimed_license": record.get("license_claimed_by_card"),
        "disposition": disposition,
        "exclusion_reasons": exclusions,
        "warnings": warnings,
        "training_approved": False,
        "rights_status": "pending",
    }


def build_candidate_triage(input_path: str | Path, output_path: str | Path, filtered_output_path: str | Path | None = None) -> dict[str, Any]:
    source = json.loads(Path(input_path).read_text(encoding="utf-8"))
    candidates = source.get("candidates", [])
    if not isinstance(candidates, list):
        raise ValueError("candidate report must contain a candidates list")
    assessments = [triage_candidate(x) for x in candidates if isinstance(x, dict)]
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_DATASET_CANDIDATE_TRIAGE_V1",
        "candidate_count": len(assessments),
        "prioritised_for_rights_review": sum(x["disposition"] == "prioritise_for_rights_review" for x in assessments),
        "needs_review": sum(x["disposition"] == "needs_metadata_and_rights_review" for x in assessments),
        "excluded_from_foundation_pretraining": sum(x["disposition"] == "exclude_from_foundation_pretraining" for x in assessments),
        "assessments": assessments,
        "policy": {
            "metadata_triage_only": True,
            "exclusions_are_not_truth_judgements": True,
            "license_claim_is_not_permission": True,
            "training_approved": False,
            "training_started": False,
            "weights_changed": False,
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if filtered_output_path is not None:
        excluded = {item["dataset_id"] for item in assessments if item["disposition"] == "exclude_from_foundation_pretraining"}
        filtered = {**source, "candidates": [item for item in candidates if isinstance(item, dict) and item.get("dataset_id") not in excluded],
                    "triage": {"excluded_dataset_ids": sorted(excluded), "training_approved": False}}
        filtered_destination = Path(filtered_output_path)
        filtered_destination.parent.mkdir(parents=True, exist_ok=True)
        filtered_destination.write_text(json.dumps(filtered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
