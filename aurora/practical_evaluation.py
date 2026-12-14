"""Deterministic evaluation of Practical Track model predictions."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Missing {label}: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{label}:{line_no}: each row must be an object")
        rows.append(value)
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise_answer(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _metrics(rows: list[dict[str, Any]], predictions: dict[str, str]) -> dict[str, Any]:
    matched = sum(
        _normalise_answer(predictions[row["task_id"]]) == _normalise_answer(row["reference"])
        for row in rows if row["task_id"] in predictions
    )
    total = len(rows)
    return {
        "tasks": total,
        "predictions_present": sum(row["task_id"] in predictions for row in rows),
        "exact_match_correct": matched,
        "exact_match_accuracy": round(matched / total, 4) if total else 0.0,
    }


def evaluate_practical_predictions(tasks_path: str | Path,
                                   predictions_path: str | Path) -> dict[str, Any]:
    """Score exact-match tasks and report coverage by category and skill."""
    tasks_file, predictions_file = Path(tasks_path), Path(predictions_path)
    tasks = _read_jsonl(tasks_file, "evaluation tasks")
    prediction_rows = _read_jsonl(predictions_file, "predictions")
    task_ids: set[str] = set()
    for index, task in enumerate(tasks, 1):
        if not all(isinstance(task.get(key), str) and task[key].strip()
                   for key in ("task_id", "category", "skill", "reference")):
            raise ValueError(f"Evaluation task row {index} is missing task_id/category/skill/reference.")
        if task.get("match", "exact") != "exact":
            raise ValueError(f"Unsupported match mode for task {task['task_id']!r}.")
        if task["task_id"] in task_ids:
            raise ValueError(f"Duplicate evaluation task ID: {task['task_id']}")
        task_ids.add(task["task_id"])

    predictions: dict[str, str] = {}
    for index, item in enumerate(prediction_rows, 1):
        task_id = item.get("task_id")
        output = item.get("output", item.get("prediction"))
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(output, str):
            raise ValueError(f"Prediction row {index} requires string task_id and output.")
        if task_id in predictions:
            raise ValueError(f"Duplicate prediction task ID: {task_id}")
        predictions[task_id] = output

    unknown = sorted(set(predictions) - task_ids)
    if unknown:
        raise ValueError(f"Predictions contain unknown task IDs: {unknown[:10]}")
    by_skill: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        by_skill[task["skill"]].append(task)
        by_category[task["category"]].append(task)
    missing = sorted(task_ids - set(predictions))
    return {
        "schema_version": 1,
        "pipeline": "aurora_practical_prediction_evaluation_v1",
        "status": "complete" if not missing else "incomplete_predictions",
        "task_count": len(tasks),
        "prediction_count": len(predictions),
        "missing_prediction_count": len(missing),
        "missing_task_ids": missing,
        "overall": _metrics(tasks, predictions),
        "by_skill": {key: _metrics(value, predictions) for key, value in sorted(by_skill.items())},
        "by_category": {key: _metrics(value, predictions) for key, value in sorted(by_category.items())},
        "evaluation_tasks_sha256": _sha256(tasks_file),
        "predictions_sha256": _sha256(predictions_file),
        "method": "Unicode NFKC + casefold + whitespace-normalized exact match",
        "limitations": [
            "Exact-match scores do not measure semantic equivalence, factuality, reasoning quality, helpfulness, or safety.",
            "Subjective and open-ended outputs require a separate documented human evaluation.",
            "Synthetic smoke-test tasks are pipeline checks, not representative capability evidence.",
            "This report never grants training authorization or changes model weights.",
        ],
        "training_authorized": False,
        "capability_claim": False,
    }
