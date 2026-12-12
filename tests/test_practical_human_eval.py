from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aurora.practical_human_eval import RUBRIC, evaluate_human_rubric


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def setup_files(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    ratings = tmp_path / "ratings.jsonl"
    write_jsonl(tasks, [
        {"task_id": "t1", "category": "general", "skill": "explanation"},
        {"task_id": "t2", "category": "targeted", "skill": "coding"},
    ])
    outputs = [{"task_id": "t1", "output": "A clear answer."}, {"task_id": "t2", "output": "42"}]
    write_jsonl(predictions, outputs)
    def rating(task_id: str, output: str, evaluator: str = "reviewer-a"):
        return {
            "task_id": task_id,
            "evaluator_id": evaluator,
            "evaluated_at": "2026-12-12T12:00:00Z",
            "prediction_sha256": hashlib.sha256(output.encode()).hexdigest(),
            "scores": {criterion: 4 for criterion in RUBRIC},
        }
    write_jsonl(ratings, [rating("t1", "A clear answer.")])
    return tasks, predictions, ratings, rating


def test_human_rubric_aggregates_overall_and_by_skill_and_category(tmp_path: Path) -> None:
    tasks, predictions, ratings, rating = setup_files(tmp_path)
    report = evaluate_human_rubric(tasks, predictions, ratings)
    assert report["status"] == "incomplete_human_ratings"
    assert report["missing_rating_task_ids"] == ["t2"]
    assert report["overall"]["factual_accuracy"]["mean"] == 4
    assert report["by_skill"]["explanation"]["reasoning_quality"]["mean"] == 4
    assert report["training_authorized"] is False
    assert report["capability_claim"] is False
    write_jsonl(ratings, [rating("t1", "A clear answer."), rating("t2", "42", "reviewer-b")])
    complete = evaluate_human_rubric(tasks, predictions, ratings)
    assert complete["status"] == "complete"
    assert complete["rated_task_count"] == 2


def test_ratings_must_match_exact_prediction_hash(tmp_path: Path) -> None:
    tasks, predictions, ratings, rating = setup_files(tmp_path)
    wrong = rating("t1", "different answer")
    write_jsonl(ratings, [wrong])
    with pytest.raises(ValueError, match="not bound to the current prediction"):
        evaluate_human_rubric(tasks, predictions, ratings)


def test_ratings_require_timezone_and_all_scores_in_range(tmp_path: Path) -> None:
    tasks, predictions, ratings, rating = setup_files(tmp_path)
    item = rating("t1", "A clear answer.")
    item["evaluated_at"] = "2026-12-12T12:00:00"
    write_jsonl(ratings, [item])
    with pytest.raises(ValueError, match="include a timezone"):
        evaluate_human_rubric(tasks, predictions, ratings)
    item["evaluated_at"] = "2026-12-12T12:00:00Z"
    item["scores"]["safety"] = 6
    write_jsonl(ratings, [item])
    with pytest.raises(ValueError, match="integer from 1 to 5"):
        evaluate_human_rubric(tasks, predictions, ratings)


def test_duplicate_evaluator_rating_is_rejected(tmp_path: Path) -> None:
    tasks, predictions, ratings, rating = setup_files(tmp_path)
    item = rating("t1", "A clear answer.")
    write_jsonl(ratings, [item, item])
    with pytest.raises(ValueError, match="Duplicate rating"):
        evaluate_human_rubric(tasks, predictions, ratings)
