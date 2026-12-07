"""AURORA's Hugging Face ecosystem map beyond dataset collection.

This module creates a safe, review-first plan for research, components,
prototyping, evaluation, inference benchmarking, artifact versioning and
optional compute. It does not call remote services, download checkpoints,
launch jobs, grant training approval or change model weights.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXPECTED_CAPABILITIES = {
    "model_research", "libraries_and_components", "spaces_prototypes",
    "inference_benchmarking", "evaluation_and_leaderboards", "compute_jobs",
    "artifact_versioning", "documentation_and_collaboration",
}


class HuggingFaceEcosystemError(ValueError):
    """Raised when the Hugging Face ecosystem catalog is invalid."""


def load_huggingface_ecosystem(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HuggingFaceEcosystemError(f"Cannot read ecosystem catalog: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise HuggingFaceEcosystemError("Unsupported Hugging Face ecosystem catalog.")
    capabilities = payload.get("capabilities")
    if not isinstance(capabilities, list):
        raise HuggingFaceEcosystemError("capabilities must be a list.")
    ids = [item.get("id") for item in capabilities if isinstance(item, dict)]
    if len(ids) != len(capabilities) or len(ids) != len(set(ids)):
        raise HuggingFaceEcosystemError("Every capability must be an object with a unique id.")
    missing = EXPECTED_CAPABILITIES - set(ids)
    if missing:
        raise HuggingFaceEcosystemError(f"Missing ecosystem capabilities: {sorted(missing)}")
    policy = payload.get("policy")
    if not isinstance(policy, dict):
        raise HuggingFaceEcosystemError("policy must be an object.")
    if policy.get("no_remote_jobs_are_launched_by_this_catalog") is not True:
        raise HuggingFaceEcosystemError("Catalog must explicitly prohibit automatic remote job launches.")
    if policy.get("no_training_authorization_is_granted") is not True:
        raise HuggingFaceEcosystemError("Catalog must not grant training authorization.")
    for item in capabilities:
        if not all(isinstance(item.get(key), str) and item[key] for key in ("name", "kind", "status", "official_url", "gate")):
            raise HuggingFaceEcosystemError(f"Capability {item.get('id')} is missing required metadata.")
        if not item["official_url"].startswith("https://huggingface.co/"):
            raise HuggingFaceEcosystemError(f"Capability {item['id']} has a non-Hugging Face official URL.")
        if not isinstance(item.get("uses"), list) or not item["uses"]:
            raise HuggingFaceEcosystemError(f"Capability {item['id']} must list concrete uses.")
    compute = next(item for item in capabilities if item["id"] == "compute_jobs")
    if compute["status"] != "disabled_pending_cost_review":
        raise HuggingFaceEcosystemError("Remote compute must remain disabled pending explicit cost review.")
    return payload


def build_huggingface_ecosystem_report(path: str | Path) -> dict[str, Any]:
    catalog = load_huggingface_ecosystem(path)
    capabilities = catalog["capabilities"]
    return {
        "schema_version": 1,
        "provider": "huggingface",
        "purpose": catalog["purpose"],
        "capability_count": len(capabilities),
        "capabilities": [
            {
                "id": item["id"],
                "name": item["name"],
                "kind": item["kind"],
                "status": item["status"],
                "official_url": item["official_url"],
                "aurora_uses": item["uses"],
                "integration_gate": item["gate"],
                "examples": item.get("examples", []),
                "aurora_lanes": item.get("aurora_lanes", []),
            }
            for item in capabilities
        ],
        "safety_and_execution": {
            "remote_api_calls_made": False,
            "models_downloaded": False,
            "remote_jobs_launched": False,
            "paid_compute_enabled": False,
            "training_authorized": False,
            "weights_changed": False,
            "corpus_ingestion_performed": False,
        },
        "policy": catalog["policy"],
    }
