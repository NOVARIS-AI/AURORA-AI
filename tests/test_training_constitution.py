import json
import pytest
from aurora.training_constitution import validate_constitution

def base():
    return {
        "schema_version": 1, "constitution_id": "aurora.training-constitution",
        "status": "living_research_specification",
        "scope": {"geography": "worldwide", "languages": "open-ended multilingual coverage",
                  "multimodal_policy": {"no_modality_is_optional_in_the_long_term_goal": True,
                    "modalities": ["text_and_code", "images_and_diagrams", "audio_and_speech",
                      "music_and_non_speech_audio", "video_and_temporal_events",
                      "spatial_geometry_and_3d", "scientific_and_sensor_data",
                      "structured_tables_and_graphs"]},
                  "knowledge_routes": ["formal", "informal", "non_certified", "indigenous", "apprenticeship", "self_directed"]},
        "capability_domains": [
            {"id": key, "name": key, "goal": "goal", "capabilities": ["x"],
             "task_families": ["x"], "evaluation": ["x"], "data_needs": ["x"]}
            for key in [
                "knowledge_and_world_understanding", "reasoning_and_problem_solving",
                "learning_and_adaptation", "world_models_and_simulation",
                "technical_and_practical_competence", "language_and_communication",
                "multimodal_perception_and_alignment", "evidence_ethics_and_safety"
            ]
        ],
        "training_stages": [{"id": "S0", "purpose": "p", "objectives": ["o"], "gate": "g"}],
        "objective_families": [{"id": "o", "stage": "S0", "signal": "s", "caveat": "c"}],
        "evaluation_protocol": {"split_policy": ["s"], "reporting": ["r"], "promotion": "p"},
        "data_admission": {"independent_axes": {k: ["x"] for k in
            ["truth", "evidence_quality", "rights", "privacy", "safety", "training_eligibility"]}}
    }

def test_accepts_open_world_global_capability_spec():
    validate_constitution(base())

def test_rejects_geographically_narrow_specification():
    data = base()
    data["scope"]["geography"] = "Europe only"
    with pytest.raises(ValueError, match="worldwide"):
        validate_constitution(data)

def test_rejects_missing_capability_domain():
    data = base()
    data["capability_domains"].pop()
    with pytest.raises(ValueError, match="missing required"):
        validate_constitution(data)

def test_rejects_objective_pointing_to_unknown_stage():
    data = base()
    data["objective_families"][0]["stage"] = "S99"
    with pytest.raises(ValueError, match="unknown stage"):
        validate_constitution(data)

def test_rejects_collapsed_or_missing_governance_axis():
    data = base()
    del data["data_admission"]["independent_axes"]["rights"]
    with pytest.raises(ValueError, match="rights"):
        validate_constitution(data)

def test_rejects_text_only_training_scope():
    data = base()
    data["scope"]["multimodal_policy"]["modalities"] = ["text_and_code"]
    with pytest.raises(ValueError, match="missing one or more"):
        validate_constitution(data)
