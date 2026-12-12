from __future__ import annotations

import json
from pathlib import Path

import pytest

from aurora.practical_evaluation import evaluate_practical_predictions


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_scores_overall_skill_and_category_and_tracks_missing(tmp_path: Path) -> None:
    tasks = tmp_path / "eval_tasks.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(tasks, [
        {"task_id": "m1", "category": "targeted", "skill": "quantitative_reasoning", "prompt": "2+2?", "reference": "4"},
        {"task_id": "c1", "category": "targeted", "skill": "coding", "prompt": "len([])?", "reference": "0"},
        {"task_id": "g1", "category": "general", "skill": "explanation", "prompt": "Explain API", "reference": "A defined interface"},
    ])
    write_jsonl(predictions, [
        {"task_id": "m1", "output": " 4 "},
        {"task_id": "c1", "output": "5"},
    ])
    report = evaluate_practical_predictions(tasks, predictions)
    assert report["overall"]["exact_match_correct"] == 1
    assert report["overall"]["exact_match_accuracy"] == pytest.approx(0.3333)
    assert report["missing_prediction_count"] == 1
    assert report["by_skill"]["coding"]["exact_match_accuracy"] == 0
    assert report["by_category"]["targeted"]["tasks"] == 2
    assert report["training_authorized"] is False
    assert report["capability_claim"] is False


def test_unicode_normalization_and_whitespace_are_handled(tmp_path: Path) -> None:
    tasks, predictions = tmp_path / "tasks.jsonl", tmp_path / "predictions.jsonl"
    write_jsonl(tasks, [{"task_id": "x", "category": "general", "skill": "language_awareness", "reference": "Café  READY"}])
    write_jsonl(predictions, [{"task_id": "x", "output": "cafe\u0301   ready"}])
    report = evaluate_practical_predictions(tasks, predictions)
    assert report["overall"]["exact_match_accuracy"] == 1


def test_unknown_duplicate_and_unsupported_task_ids_block(tmp_path: Path) -> None:
    tasks, predictions = tmp_path / "tasks.jsonl", tmp_path / "predictions.jsonl"
    write_jsonl(tasks, [{"task_id": "x", "category": "general", "skill": "coding", "reference": "1"}])
    write_jsonl(predictions, [{"task_id": "unknown", "output": "1"}])
    with pytest.raises(ValueError, match="unknown task IDs"):
        evaluate_practical_predictions(tasks, predictions)
    write_jsonl(predictions, [{"task_id": "x", "output": "1"}, {"task_id": "x", "output": "1"}])
    with pytest.raises(ValueError, match="Duplicate prediction"):
        evaluate_practical_predictions(tasks, predictions)


def test_duplicate_task_ids_and_bad_json_are_rejected(tmp_path: Path) -> None:
    tasks, predictions = tmp_path / "tasks.jsonl", tmp_path / "predictions.jsonl"
    write_jsonl(tasks, [
        {"task_id": "x", "category": "general", "skill": "coding", "reference": "1"},
        {"task_id": "x", "category": "general", "skill": "coding", "reference": "1"},
    ])
    write_jsonl(predictions, [])
    with pytest.raises(ValueError, match="Duplicate evaluation task ID"):
        evaluate_practical_predictions(tasks, predictions)
    tasks.write_text("{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        evaluate_practical_predictions(tasks, predictions)
