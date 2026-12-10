"""Score and compare Practical Track model outputs on a fixed task set.

This module is pure Python: it never loads a model and never imports PyTorch.
Generation happens in the Kaggle notebook, which saves one predictions file per
model. This module reads those files, scores them against the fixed task set and
compares a fine-tuned model with its own base model.

Task file (JSONL), one object per line:
    task_id    unique non-empty string
    category   "targeted" (what the fine-tune is meant to improve) or
               "general" (checks the fine-tune did not break other abilities)
    prompt     the user message given to the model
    reference  accepted answer string, or a non-empty list of accepted strings
    match      optional, "exact" (default) or "contains"

Predictions file (JSONL), one object per line: task_id and output (a string).

The comparison is deliberately cautious. With fewer than MIN_TASKS_FOR_CLAIM
tasks in a category, or when a paired sign test does not separate the models, the
report says so instead of naming a winner.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
CATEGORIES = ("targeted", "general")
MATCH_MODES = ("exact", "contains")
MIN_TASKS_FOR_CLAIM = 30
SIGNIFICANCE_LEVEL = 0.05

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_EDGE_PUNCTUATION = " .,;:!?\"'"


class PracticalEvalError(ValueError):
    """Raised when a task file, predictions file or report input is malformed."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file of objects, reporting the line number of any bad row."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PracticalEvalError(f"{path}: line {number} is not valid JSON.") from exc
            if not isinstance(value, dict):
                raise PracticalEvalError(f"{path}: line {number} must be a JSON object.")
            rows.append(value)
    return rows


def validate_tasks(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return normalised tasks, or raise PracticalEvalError describing the first problem."""
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise PracticalEvalError(f"Task {index}: task_id must be a non-empty string.")
        if task_id in seen:
            raise PracticalEvalError(f"Task {index}: duplicate task_id {task_id!r}.")
        seen.add(task_id)
        category = row.get("category")
        if category not in CATEGORIES:
            raise PracticalEvalError(
                f"Task {task_id!r}: category must be one of {', '.join(CATEGORIES)}."
            )
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise PracticalEvalError(f"Task {task_id!r}: prompt must be a non-empty string.")
        reference = row.get("reference")
        references = [reference] if isinstance(reference, str) else reference
        if (
            not isinstance(references, list)
            or not references
            or not all(isinstance(item, str) and normalize_text(item) for item in references)
        ):
            raise PracticalEvalError(
                f"Task {task_id!r}: reference must be a non-empty string or a non-empty list of strings."
            )
        match = row.get("match", "exact")
        if match not in MATCH_MODES:
            raise PracticalEvalError(
                f"Task {task_id!r}: match must be one of {', '.join(MATCH_MODES)}."
            )
        tasks.append(
            {
                "task_id": task_id,
                "category": category,
                "prompt": prompt,
                "references": list(references),
                "match": match,
            }
        )
    if not tasks:
        raise PracticalEvalError("The task file contains no tasks.")
    return tasks


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    return validate_tasks(read_jsonl(path))


def read_predictions(path: str | Path) -> dict[str, str]:
    """Map task_id to the model output; duplicate task IDs are an error."""
    predictions: dict[str, str] = {}
    for number, row in enumerate(read_jsonl(path), start=1):
        task_id = row.get("task_id")
        output = row.get("output")
        if not isinstance(task_id, str) or not isinstance(output, str):
            raise PracticalEvalError(
                f"{path}: row {number} needs a string task_id and a string output."
            )
        if task_id in predictions:
            raise PracticalEvalError(f"{path}: duplicate prediction for task {task_id!r}.")
        predictions[task_id] = output
    return predictions


def normalize_text(value: str) -> str:
    """Remove reasoning blocks, fold case and width, collapse spaces, trim edge punctuation."""
    without_thinking = _THINK_RE.sub(" ", value)
    folded = unicodedata.normalize("NFKC", without_thinking).casefold()
    collapsed = _SPACE_RE.sub(" ", folded).strip()
    return collapsed.strip(_EDGE_PUNCTUATION).strip()


def score_task(task: dict[str, Any], output: str) -> bool:
    """True when the output satisfies one of the task's accepted references."""
    answer = normalize_text(output)
    references = [normalize_text(item) for item in task["references"]]
    if task["match"] == "contains":
        return any(item in answer for item in references)
    return any(item == answer for item in references)


def score_model(tasks: list[dict[str, Any]], predictions: dict[str, str]) -> dict[str, Any]:
    """Score one model. A task with no prediction counts as wrong and is reported as missing."""
    results: dict[str, bool] = {}
    missing = 0
    for task in tasks:
        output = predictions.get(task["task_id"])
        if output is None:
            missing += 1
            results[task["task_id"]] = False
        else:
            results[task["task_id"]] = score_task(task, output)
    return {"results": results, "missing": missing}


def sign_test_p_value(gained: int, lost: int) -> float:
    """Two-sided exact sign test on paired disagreements (gained vs lost tasks)."""
    if gained < 0 or lost < 0:
        raise PracticalEvalError("gained and lost must be non-negative.")
    total = gained + lost
    if total == 0:
        return 1.0
    smaller = min(gained, lost)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / (2**total)
    return min(1.0, 2 * tail)


def _verdict(count: int, gained: int, lost: int) -> tuple[str, float]:
    p_value = sign_test_p_value(gained, lost)
    if count < MIN_TASKS_FOR_CLAIM:
        return "too_few_tasks", p_value
    if p_value < SIGNIFICANCE_LEVEL and gained > lost:
        return "tuned_better", p_value
    if p_value < SIGNIFICANCE_LEVEL and lost > gained:
        return "base_better", p_value
    return "no_clear_difference", p_value


def compare_models(
    tasks: list[dict[str, Any]],
    base_predictions: dict[str, str],
    tuned_predictions: dict[str, str],
) -> dict[str, Any]:
    """Compare a fine-tuned model with its own base model on the same fixed tasks."""
    base = score_model(tasks, base_predictions)
    tuned = score_model(tasks, tuned_predictions)
    categories: dict[str, Any] = {}
    for category in CATEGORIES:
        members = [task["task_id"] for task in tasks if task["category"] == category]
        count = len(members)
        base_correct = sum(base["results"][task_id] for task_id in members)
        tuned_correct = sum(tuned["results"][task_id] for task_id in members)
        gained = [t for t in members if tuned["results"][t] and not base["results"][t]]
        lost = [t for t in members if base["results"][t] and not tuned["results"][t]]
        verdict, p_value = _verdict(count, len(gained), len(lost))
        categories[category] = {
            "task_count": count,
            "base_correct": base_correct,
            "tuned_correct": tuned_correct,
            "base_accuracy": base_correct / count if count else None,
            "tuned_accuracy": tuned_correct / count if count else None,
            "accuracy_delta": (tuned_correct - base_correct) / count if count else None,
            "gained_task_ids": gained,
            "lost_task_ids": lost,
            "sign_test_p_value": p_value,
            "enough_tasks_for_a_claim": count >= MIN_TASKS_FOR_CLAIM,
            "verdict": verdict,
        }
    general = categories["general"]
    regression = (
        general["task_count"] > 0
        and general["tuned_correct"] < general["base_correct"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_count": len(tasks),
        "missing_predictions": {"base": base["missing"], "tuned": tuned["missing"]},
        "categories": categories,
        "general_accuracy_dropped": regression,
        "notes": [
            f"A verdict other than too_few_tasks needs at least {MIN_TASKS_FOR_CLAIM} tasks in the category.",
            "tuned_better and base_better use a two-sided exact sign test on paired disagreements at p < 0.05.",
            "One run per model; seed-to-seed variation is not measured. Missing predictions count as wrong.",
        ],
    }


def summarize(report: dict[str, Any]) -> list[str]:
    """Short plain-text lines for a console summary of a comparison report."""
    lines = [
        f"Tasks: {report['task_count']}; missing predictions "
        f"base={report['missing_predictions']['base']} tuned={report['missing_predictions']['tuned']}"
    ]
    for category in CATEGORIES:
        entry = report["categories"][category]
        if entry["task_count"] == 0:
            lines.append(f"{category}: no tasks")
            continue
        lines.append(
            f"{category}: base {entry['base_correct']}/{entry['task_count']}, "
            f"tuned {entry['tuned_correct']}/{entry['task_count']}, "
            f"gained {len(entry['gained_task_ids'])}, lost {len(entry['lost_task_ids'])}, "
            f"p={entry['sign_test_p_value']:.4f}, verdict={entry['verdict']}"
        )
    if report["general_accuracy_dropped"]:
        lines.append("Warning: general accuracy dropped after fine-tuning.")
    return lines
