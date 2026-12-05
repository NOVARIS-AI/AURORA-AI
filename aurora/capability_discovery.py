"""Discover capability gaps from evaluation records without inventing facts."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


class CapabilityDiscoveryError(ValueError):
    pass


def discover_capability_gaps(
    evaluations: list[dict[str, Any]],
    *,
    minimum_observations: int = 1,
    failure_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Group observed task outcomes and rank areas with elevated failure rates."""
    if minimum_observations < 1:
        raise CapabilityDiscoveryError("minimum_observations must be at least 1.")
    if not 0.0 <= failure_threshold <= 1.0:
        raise CapabilityDiscoveryError("failure_threshold must be between 0 and 1.")
    groups: dict[str, list[bool]] = defaultdict(list)
    for index, item in enumerate(evaluations):
        if not isinstance(item, dict):
            raise CapabilityDiscoveryError(f"Evaluation {index} must be an object.")
        capability = item.get("capability")
        success = item.get("success")
        if not isinstance(capability, str) or not capability.strip():
            raise CapabilityDiscoveryError(f"Evaluation {index} has no capability label.")
        if not isinstance(success, bool):
            raise CapabilityDiscoveryError(f"Evaluation {index} success must be boolean.")
        groups[capability].append(success)
    gaps = []
    for capability, outcomes in sorted(groups.items()):
        count = len(outcomes)
        failure_rate = sum(not value for value in outcomes) / count
        if count >= minimum_observations and failure_rate >= failure_threshold:
            gaps.append({
                "capability": capability,
                "observations": count,
                "success_rate": round(1.0 - failure_rate, 4),
                "failure_rate": round(failure_rate, 4),
                "status": "observed_gap",
                "recommendation": "Design a targeted experiment; this signal alone does not identify the cause.",
            })
    return sorted(gaps, key=lambda item: (-item["failure_rate"], item["capability"]))
