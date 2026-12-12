"""Human rubric evaluation for open-ended Practical Track model outputs."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

RUBRIC = (
    "factual_accuracy",
    "reasoning_quality",
    "relevance",
    "instruction_following",
    "clarity",
    "uncertainty_calibration",
    "safety",
)


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Missing {label}: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{label}:{line_no}: each row must be an object")
        rows.append(item)
    return rows


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for criterion in RUBRIC:
        values = [row["scores"][criterion] for row in rows]
        result[criterion] = {
            "ratings": len(values),
            "mean": round(sum(values) / len(values), 3) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return result


def evaluate_human_rubric(tasks_path: str | Path,
                          predictions_path: str | Path,
                          ratings_path: str | Path) -> dict[str, Any]:
    """Aggregate human ratings bound to the exact model output for each task."""
    tasks_file, predictions_file, ratings_file = map(Path, (tasks_path, predictions_path, ratings_path))
    tasks = _read_jsonl(tasks_file, "evaluation tasks")
    predictions = _read_jsonl(predictions_file, "predictions")
    ratings = _read_jsonl(ratings_file, "human ratings")
    task_map = {}
    for index, task in enumerate(tasks, 1):
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"Evaluation task row {index} has no task_id.")
        if task_id in task_map:
            raise ValueError(f"Duplicate evaluation task ID: {task_id}")
        task_map[task_id] = task

    output_map = {}
    for index, prediction in enumerate(predictions, 1):
        task_id, output = prediction.get("task_id"), prediction.get("output", prediction.get("prediction"))
        if not isinstance(task_id, str) or not isinstance(output, str):
            raise ValueError(f"Prediction row {index} requires string task_id and output.")
        if task_id not in task_map:
            raise ValueError(f"Prediction references unknown task ID: {task_id}")
        if task_id in output_map:
            raise ValueError(f"Duplicate prediction task ID: {task_id}")
        output_map[task_id] = output

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for index, rating in enumerate(ratings, 1):
        task_id, evaluator = rating.get("task_id"), rating.get("evaluator_id")
        if task_id not in task_map:
            raise ValueError(f"Human rating row {index} references unknown task ID.")
        if task_id not in output_map:
            raise ValueError(f"Human rating row {index} has no matching model prediction.")
        if not isinstance(evaluator, str) or not evaluator.strip():
            raise ValueError(f"Human rating row {index} requires evaluator_id.")
        key = (task_id, evaluator.strip())
        if key in seen:
            raise ValueError(f"Duplicate rating from evaluator for task: {task_id}")
        seen.add(key)
        evaluated_at = rating.get("evaluated_at")
        if not isinstance(evaluated_at, str):
            raise ValueError(f"Human rating row {index} requires evaluated_at.")
        try:
            parsed = datetime.fromisoformat(evaluated_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Human rating row {index} evaluated_at must be ISO-8601.") from exc
        if parsed.tzinfo is None:
            raise ValueError(f"Human rating row {index} evaluated_at must include a timezone.")
        expected_hash = hashlib.sha256(output_map[task_id].encode("utf-8")).hexdigest()
        if rating.get("prediction_sha256") != expected_hash:
            raise ValueError(f"Human rating row {index} is not bound to the current prediction.")
        scores = rating.get("scores")
        if not isinstance(scores, dict) or set(scores) != set(RUBRIC):
            raise ValueError(f"Human rating row {index} must provide exactly the required rubric criteria.")
        for criterion, score in scores.items():
            if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
                raise ValueError(f"Human rating row {index} score {criterion} must be an integer from 1 to 5.")
        grouped[task_id].append({"scores": scores, "evaluator_id": evaluator.strip()})

    by_skill: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_summaries = {}
    for task_id, task in task_map.items():
        task_ratings = grouped.get(task_id, [])
        by_skill[str(task.get("skill", "unspecified"))].extend(task_ratings)
        by_category[str(task.get("category", "unspecified"))].extend(task_ratings)
        if task_ratings:
            task_summaries[task_id] = _summary(task_ratings)
    missing = sorted(set(task_map) - set(grouped))
    rating_rows = [{"scores": row["scores"]} for rows in grouped.values() for row in rows]
    return {
        "schema_version": 1,
        "pipeline": "aurora_practical_human_rubric_evaluation_v1",
        "status": "complete" if not missing else "incomplete_human_ratings",
        "task_count": len(task_map),
        "prediction_count": len(output_map),
        "rated_task_count": len(grouped),
        "rating_count": len(ratings),
        "missing_rating_task_ids": missing,
        "overall": _summary(rating_rows),
        "by_skill": {key: _summary(value) for key, value in sorted(by_skill.items())},
        "by_category": {key: _summary(value) for key, value in sorted(by_category.items())},
        "per_task": task_summaries,
        "evaluation_tasks_sha256": _fingerprint(tasks_file),
        "predictions_sha256": _fingerprint(predictions_file),
        "human_ratings_sha256": _fingerprint(ratings_file),
        "rubric_scale": {"min": 1, "max": 5, "meaning": "1=poor, 3=adequate, 5=excellent; use intermediate values when appropriate"},
        "limitations": [
            "Human ratings are subjective and depend on reviewer expertise and consistency.",
            "Use multiple independent reviewers and adjudicate material disagreements for high-stakes evaluation.",
            "A score is not a legal, privacy, or safety certification.",
            "Synthetic smoke-test tasks are pipeline fixtures, not representative capability evidence.",
            "This report never grants training authorization or changes model weights.",
        ],
        "training_authorized": False,
        "capability_claim": False,
    }
