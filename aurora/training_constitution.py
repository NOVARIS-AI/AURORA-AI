"""Validation helpers for AURORA's living foundation-model training constitution."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

REQUIRED_DOMAINS = {
    "knowledge_and_world_understanding", "reasoning_and_problem_solving",
    "learning_and_adaptation", "world_models_and_simulation",
    "technical_and_practical_competence", "language_and_communication",
    "multimodal_perception_and_alignment", "evidence_ethics_and_safety",
}

def load_constitution(path: str | Path = "configs/training-constitution.json",
                      ontology_path: str | Path = "configs/universal-subject-ontology.json") -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    ontology = None
    if ontology_path is not None:
        with Path(ontology_path).open(encoding="utf-8") as handle:
            ontology = json.load(handle)
    validate_constitution(data, ontology=ontology)
    return data

def validate_constitution(data: dict[str, Any], *, ontology: dict[str, Any] | None = None) -> None:
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("constitution must be an object with schema_version=1")
    if data.get("constitution_id") != "aurora.training-constitution":
        raise ValueError("unexpected constitution_id")
    if data.get("status") != "living_research_specification":
        raise ValueError("constitution must remain explicitly open to revision")
    scope = data.get("scope")
    if not isinstance(scope, dict) or scope.get("geography") != "worldwide":
        raise ValueError("scope must explicitly be worldwide")
    if "open-ended" not in str(scope.get("languages", "")):
        raise ValueError("language coverage must remain open-ended")
    multimodal = scope.get("multimodal_policy")
    required_modalities = {"text_and_code", "images_and_diagrams", "audio_and_speech",
                           "music_and_non_speech_audio", "video_and_temporal_events",
                           "spatial_geometry_and_3d", "scientific_and_sensor_data",
                           "structured_tables_and_graphs"}
    if not isinstance(multimodal, dict) or multimodal.get("no_modality_is_optional_in_the_long_term_goal") is not True:
        raise ValueError("multimodal learning must be a core long-term commitment")
    if not required_modalities.issubset(set(multimodal.get("modalities", []))):
        raise ValueError("multimodal scope is missing one or more required modality families")
    routes = scope.get("knowledge_routes", [])
    for route in ("formal", "informal", "non_certified", "indigenous", "apprenticeship", "self_directed"):
        if route not in routes:
            raise ValueError(f"missing global knowledge route: {route}")
    domains = data.get("capability_domains")
    if not isinstance(domains, list) or not domains:
        raise ValueError("capability_domains must be a non-empty list")
    ids = [row.get("id") for row in domains if isinstance(row, dict)]
    if len(ids) != len(domains) or len(ids) != len(set(ids)):
        raise ValueError("capability domains must be objects with unique ids")
    missing = REQUIRED_DOMAINS - set(ids)
    if missing:
        raise ValueError(f"missing required capability domains: {sorted(missing)}")
    for row in domains:
        for field in ("name", "goal", "capabilities", "task_families", "evaluation", "data_needs"):
            value = row.get(field)
            if not isinstance(value, str) and (not isinstance(value, list) or not value):
                raise ValueError(f"domain {row['id']} needs non-empty {field}")
    stages = data.get("training_stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("training_stages must be a non-empty list")
    stage_ids = [row.get("id") for row in stages if isinstance(row, dict)]
    if len(stage_ids) != len(stages) or len(stage_ids) != len(set(stage_ids)):
        raise ValueError("training stages must have unique ids")
    stage_set = set(stage_ids)
    for row in stages:
        if not row.get("purpose") or not row.get("objectives") or not row.get("gate"):
            raise ValueError(f"stage {row.get('id')} needs purpose, objectives and gate")
    objectives = data.get("objective_families")
    if not isinstance(objectives, list) or not objectives:
        raise ValueError("objective_families must be a non-empty list")
    for row in objectives:
        if row.get("stage") not in stage_set:
            raise ValueError(f"objective {row.get('id')} references unknown stage")
        if not row.get("signal") or not row.get("caveat"):
            raise ValueError(f"objective {row.get('id')} needs signal and caveat")
    evaluation = data.get("evaluation_protocol", {})
    if not evaluation.get("split_policy") or not evaluation.get("reporting") or not evaluation.get("promotion"):
        raise ValueError("evaluation protocol is incomplete")
    admission = data.get("data_admission", {})
    axes = admission.get("independent_axes", {})
    for axis in ("truth", "evidence_quality", "rights", "privacy", "safety", "training_eligibility"):
        if not axes.get(axis):
            raise ValueError(f"data admission is missing independent axis: {axis}")
    if ontology is not None:
        known = {row.get("id") for row in ontology.get("subjects", [])}
        if not known:
            raise ValueError("subject ontology has no known subjects")
        # Capability domains intentionally remain cross-cutting and open-world;
        # they are not forced into a one-to-one subject mapping.
        if ontology.get("scope") and "Open-world" not in ontology["scope"]:
            raise ValueError("subject ontology must retain open-world scope")
