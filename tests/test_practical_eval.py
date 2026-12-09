import json
import math

import pytest

from aurora.practical_eval import (
    MIN_TASKS_FOR_CLAIM,
    PracticalEvalError,
    compare_models,
    load_tasks,
    normalize_text,
    read_predictions,
    score_task,
    sign_test_p_value,
    summarize,
    validate_tasks,
)


def _task(task_id, category="targeted", reference="paris", match="exact", prompt="Capital of France?"):
    return {
        "task_id": task_id,
        "category": category,
        "prompt": prompt,
        "reference": reference,
        "match": match,
    }


def test_validate_tasks_normalises_and_defaults_match():
    tasks = validate_tasks([{"task_id": "a", "category": "general", "prompt": "p", "reference": "x"}])
    assert tasks == [
        {"task_id": "a", "category": "general", "prompt": "p", "references": ["x"], "match": "exact"}
    ]


@pytest.mark.parametrize(
    "rows, fragment",
    [
        ([], "no tasks"),
        ([_task("a"), _task("a")], "duplicate"),
        ([_task("a", category="other")], "category"),
        ([_task(" ")], "task_id"),
        ([_task("a", prompt="  ")], "prompt"),
        ([_task("a", reference=[])], "reference"),
        ([_task("a", reference=["ok", " "])], "reference"),
        ([_task("a", match="fuzzy")], "match"),
    ],
)
def test_validate_tasks_rejects_bad_input(rows, fragment):
    with pytest.raises(PracticalEvalError, match=fragment):
        validate_tasks(rows)


def test_normalize_text_strips_thinking_case_space_and_edge_punctuation():
    assert normalize_text("<think>hmm\nlet me see</think>\n  Paris. ") == "paris"
    assert normalize_text('  "The  Answer"!  ') == "the answer"
    assert normalize_text("ＰＡＲＩＳ") == "paris"


def test_score_task_exact_and_contains():
    exact = validate_tasks([_task("a", reference=["paris", "city of paris"])])[0]
    assert score_task(exact, "Paris.")
    assert score_task(exact, "City of Paris")
    assert not score_task(exact, "It is Paris")
    contains = validate_tasks([_task("b", reference="paris", match="contains")])[0]
    assert score_task(contains, "The capital is Paris, of course.")
    assert not score_task(contains, "Lyon")


def test_sign_test_known_values():
    assert sign_test_p_value(0, 0) == 1.0
    assert sign_test_p_value(5, 5) == 1.0
    assert math.isclose(sign_test_p_value(10, 0), 2 / 1024)
    assert math.isclose(sign_test_p_value(0, 10), 2 / 1024)
    with pytest.raises(PracticalEvalError):
        sign_test_p_value(-1, 0)


def _paired_setup(targeted, general):
    """Build tasks plus predictions. Each entry is (base_right, tuned_right)."""
    rows, base, tuned = [], {}, {}
    for category, pairs in (("targeted", targeted), ("general", general)):
        for index, (base_right, tuned_right) in enumerate(pairs):
            task_id = f"{category}-{index}"
            rows.append(_task(task_id, category=category))
            base[task_id] = "paris" if base_right else "lyon"
            tuned[task_id] = "paris" if tuned_right else "lyon"
    return validate_tasks(rows), base, tuned


def test_compare_reports_a_clear_gain_without_general_regression():
    # 30 targeted tasks: 12 gained, 0 lost. 30 general tasks: identical.
    targeted = [(False, True)] * 12 + [(True, True)] * 18
    general = [(True, True)] * 30
    tasks, base, tuned = _paired_setup(targeted, general)
    report = compare_models(tasks, base, tuned)
    entry = report["categories"]["targeted"]
    assert entry["verdict"] == "tuned_better"
    assert entry["base_correct"] == 18 and entry["tuned_correct"] == 30
    assert len(entry["gained_task_ids"]) == 12 and entry["lost_task_ids"] == []
    assert entry["accuracy_delta"] == pytest.approx(12 / 30)
    assert report["categories"]["general"]["verdict"] == "no_clear_difference"
    assert report["general_accuracy_dropped"] is False


def test_compare_flags_general_regression_and_base_better():
    targeted = [(True, True)] * 30
    general = [(True, False)] * 12 + [(True, True)] * 18
    tasks, base, tuned = _paired_setup(targeted, general)
    report = compare_models(tasks, base, tuned)
    assert report["categories"]["general"]["verdict"] == "base_better"
    assert report["general_accuracy_dropped"] is True
    assert any("general accuracy dropped" in line for line in summarize(report))


def test_compare_refuses_to_name_a_winner_on_few_tasks():
    assert MIN_TASKS_FOR_CLAIM > 5
    tasks, base, tuned = _paired_setup([(False, True)] * 5, [(True, True)] * 5)
    entry = compare_models(tasks, base, tuned)["categories"]["targeted"]
    assert entry["verdict"] == "too_few_tasks"
    assert entry["enough_tasks_for_a_claim"] is False


def test_compare_counts_missing_predictions_as_wrong():
    tasks, base, tuned = _paired_setup([(True, True)] * 3, [(True, True)] * 2)
    del tuned["targeted-0"]
    report = compare_models(tasks, base, tuned)
    assert report["missing_predictions"] == {"base": 0, "tuned": 1}
    assert report["categories"]["targeted"]["tuned_correct"] == 2


def test_compare_handles_a_category_with_no_tasks():
    tasks = validate_tasks([_task("only")])
    report = compare_models(tasks, {"only": "paris"}, {"only": "paris"})
    assert report["categories"]["general"]["task_count"] == 0
    assert report["categories"]["general"]["accuracy_delta"] is None
    assert report["general_accuracy_dropped"] is False


def test_file_readers_report_bad_rows(tmp_path):
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps(_task("a")) + "\n\n", encoding="utf-8")
    assert load_tasks(tasks_path)[0]["task_id"] == "a"

    good = tmp_path / "pred.jsonl"
    good.write_text(json.dumps({"task_id": "a", "output": "Paris"}) + "\n", encoding="utf-8")
    assert read_predictions(good) == {"a": "Paris"}

    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(PracticalEvalError, match="line 1"):
        read_predictions(broken)

    duplicate = tmp_path / "dup.jsonl"
    row = json.dumps({"task_id": "a", "output": "x"})
    duplicate.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(PracticalEvalError, match="duplicate"):
        read_predictions(duplicate)

    wrong_type = tmp_path / "wrong.jsonl"
    wrong_type.write_text(json.dumps({"task_id": "a", "output": 5}) + "\n", encoding="utf-8")
    with pytest.raises(PracticalEvalError, match="string"):
        read_predictions(wrong_type)
