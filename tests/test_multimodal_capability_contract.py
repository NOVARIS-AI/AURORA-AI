import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "training-constitution.json"


def load_policy():
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    return data["scope"]["multimodal_policy"]


def test_every_declared_modality_has_understanding_and_generation_contract():
    policy = load_policy()
    modalities = policy["modalities"]
    matrix = policy["modality_capability_matrix"]
    by_name = {item["modality_family"]: item for item in matrix}

    assert len(modalities) == len(set(modalities))
    assert set(by_name) == set(modalities)

    required_fields = (
        "input_forms",
        "understanding_tasks",
        "generation_tasks",
        "transformation_tasks",
        "output_validation",
    )
    for modality in modalities:
        entry = by_name[modality]
        for field in required_fields:
            assert isinstance(entry[field], str)
            assert entry[field].strip(), f"{modality} is missing {field}"


def test_contract_requires_end_to_end_generation_not_just_input_adapters():
    policy = load_policy()
    contract = policy["capability_contract"]

    assert contract["status"] == "required_research_target_not_implemented_capability"
    assert "understand_and_reason" in contract["required_lifecycle"]
    assert "generate_predict_or_transform" in contract["required_lifecycle"]
    assert "decode_or_serialize" in contract["required_lifecycle"]
    assert "evaluate_end_to_end" in contract["required_lifecycle"]
    assert "open-world" in contract["open_world_rule"].lower()
    assert "trained end-to-end pathways" in contract["evidence_gate"]


def test_modality_universe_remains_open_ended():
    policy = load_policy()
    assert policy["modality_taxonomy_policy"].startswith("Open-world")
    assert policy["no_modality_is_optional_in_the_long_term_goal"] is True
