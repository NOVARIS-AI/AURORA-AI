"""Keep the dual-track configs, the practical notebook, the lanes registry and the
comparison code consistent with each other. Pure Python: no PyTorch required."""
import ast
import json
import re
from pathlib import Path

import pytest

from aurora import foundation_comparison, practical_eval

ROOT = Path(__file__).resolve().parents[1]
PRACTICAL = ROOT / "configs/practical-open-weight-lora.json"
DUAL = ROOT / "configs/aurora-zero-budget-dual-track.json"
LANES = ROOT / "configs/aurora-s1-lanes-registry.json"
NOTEBOOK = ROOT / "notebooks/aurora-practical-lora-kaggle.ipynb"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _notebook_code_cells():
    notebook = _load(NOTEBOOK)
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _notebook_constants():
    """Evaluate only the BASES-related literals of the setup cell, never the whole cell."""
    setup = next(source for source in _notebook_code_cells() if "BASES = {" in source)
    wanted = {"QWEN_MODULES", "BASES", "BASE_ID"}
    nodes = [
        node
        for node in ast.parse(setup).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in wanted
    ]
    namespace: dict = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "notebook-setup", "exec"), namespace)
    return namespace


def test_practical_config_bases_are_well_formed():
    config = _load(PRACTICAL)
    assert config["status"] == "template_prepared_not_trained"
    assert config["default_base"] in config["bases"]
    assert len(config["bases"]) >= 2
    for base_id, base in config["bases"].items():
        assert base["role"] in {"pipeline_test", "primary_candidate", "alternative"}, base_id
        assert base["declared_license"] == "Apache-2.0", base_id
        assert base["model_card"] == "https://huggingface.co/" + base["repo_id"], base_id
        assert base["license_check"].strip(), base_id
        assert isinstance(base["load_in_4bit"], bool), base_id
        modules = base["target_modules"]
        assert modules == "all-linear" or (
            isinstance(modules, list) and modules and all(isinstance(m, str) for m in modules)
        ), base_id
        assert base["optimizer"] == ("paged_adamw_8bit" if base["load_in_4bit"] else "adamw_torch"), base_id


def test_notebook_bases_mirror_the_config():
    config = _load(PRACTICAL)
    constants = _notebook_constants()
    assert constants["BASE_ID"] == config["default_base"]
    assert set(constants["BASES"]) == set(config["bases"])
    for base_id, spec in constants["BASES"].items():
        expected = config["bases"][base_id]
        assert spec["repo_id"] == expected["repo_id"], base_id
        assert spec["load_in_4bit"] == expected["load_in_4bit"], base_id
        assert spec["optimizer"] == expected["optimizer"], base_id
        assert spec["target_modules"] == expected["target_modules"], base_id


def test_notebook_keeps_its_safety_checks_and_holds_no_secrets():
    sources = "\n".join(_notebook_code_cells())
    assert "Instruction data repo must be private." in sources
    assert "Refusing a public adapter repo." in sources
    assert "Evaluation prompts appear in the training split" in sources
    assert 'path_in_repo=f"adapters/{BASE_ID}"' in sources
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", sources)
    for source in _notebook_code_cells():
        ast.parse(source)
    ids = [cell["id"] for cell in _load(NOTEBOOK)["cells"]]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) for cell_id in ids)


def test_evaluation_settings_match_the_code():
    evaluation = _load(PRACTICAL)["evaluation"]
    assert evaluation["min_tasks_per_category_for_a_claim"] == practical_eval.MIN_TASKS_FOR_CLAIM
    assert tuple(evaluation["task_categories"]) == practical_eval.CATEGORIES
    for key in ("compare_script", "documentation"):
        assert (ROOT / evaluation[key]).is_file(), key


def test_dual_track_config_points_at_the_practical_config():
    dual = _load(DUAL)
    practical = dual["practical_track"]
    config = _load(PRACTICAL)
    assert (ROOT / practical["config"]).is_file()
    assert practical["default_base"] == config["default_base"]
    assert practical["candidate_bases"] == list(config["bases"])
    assert "base_model" not in practical


def test_matched_comparison_settings_match_the_code():
    comparison = _load(DUAL)["foundation_track"]["matched_comparison"]
    assert comparison["matched_on"] in foundation_comparison.MATCH_CRITERIA
    assert comparison["metric"] == "bits_per_byte"
    assert comparison["tolerance"] == foundation_comparison.DEFAULT_TOLERANCE
    expected_fields = set(foundation_comparison._REQUIRED_TEXT) | set(foundation_comparison._REQUIRED_NUMBERS)
    assert set(comparison["run_report_fields"]) == expected_fields
    assert (ROOT / comparison["script"]).is_file()
    assert (ROOT / comparison["baseline_config"]).is_file()


def test_lane_phases_are_text_first_and_consistent():
    registry = _load(LANES)
    lanes = {lane["id"]: lane for lane in registry["lanes"]}
    assert len(lanes) == 20
    assert all(lane["phase"] in {"active", "parked"} for lane in lanes.values())
    active = {lane_id for lane_id, lane in lanes.items() if lane["phase"] == "active"}
    assert active == {"text_language", "code_software"}

    policy = registry["phase_policy"]
    assert set(policy["active_lanes"]) == active
    assert policy["parked_lanes_stay_in_registry"] is True
    candidates = set(policy["phase_two_candidates"])
    assert candidates and candidates <= set(lanes) - active

    dual_phases = _load(DUAL)["lane_phases"]
    assert set(dual_phases["active_lanes"]) == active
    assert set(dual_phases["phase_two_candidates"]) == candidates
    assert dual_phases["registry"] == "configs/aurora-s1-lanes-registry.json"


@pytest.mark.parametrize("path", [PRACTICAL, DUAL, LANES])
def test_changed_json_files_keep_the_repository_formatting(path):
    raw = path.read_text(encoding="utf-8")
    assert raw == json.dumps(json.loads(raw), indent=2, ensure_ascii=False) + "\n"
