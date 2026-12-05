"""Controlled, reproducible comparisons for AURORA learning experiments."""
from __future__ import annotations

import math
from typing import Any


class ExperimentError(ValueError):
    pass


def compare_experiment(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    metric: str,
    higher_is_better: bool = True,
    minimum_samples: int = 1,
) -> dict[str, Any]:
    """Compare aggregate metrics; this does not run training or promote checkpoints."""
    if minimum_samples < 1:
        raise ExperimentError("minimum_samples must be at least 1.")
    rows = []
    for label, item in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(item, dict):
            raise ExperimentError(f"{label} result must be an object.")
        value = item.get(metric)
        samples = item.get("samples")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ExperimentError(f"{label} {metric} must be a finite number.")
        if not isinstance(samples, int) or samples < minimum_samples:
            raise ExperimentError(f"{label} needs at least {minimum_samples} samples.")
        rows.append((float(value), samples))
    base, candidate_value = rows[0][0], rows[1][0]
    delta = candidate_value - base
    improved = delta > 0 if higher_is_better else delta < 0
    return {
        "metric": metric,
        "higher_is_better": higher_is_better,
        "baseline_value": base,
        "candidate_value": candidate_value,
        "absolute_delta": delta,
        "candidate_improved": improved,
        "decision": "candidate_outperformed_baseline" if improved else "no_improvement_demonstrated",
        "samples": {"baseline": rows[0][1], "candidate": rows[1][1]},
        "promotion_authorized": False,
        "note": "Aggregate comparison only; inspect uncertainty, task mix, regressions and held-out validity before any promotion.",
    }
