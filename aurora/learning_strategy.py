"""Extensible learning-strategy proposals and evidence-based selection.

Strategies are descriptions/configurations, not executable code. Unknown strategies
can be proposed, but must be reviewed and implemented behind a tested interface.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable


class StrategyError(ValueError):
    pass


@dataclass(frozen=True)
class LearningStrategy:
    strategy_id: str
    name: str
    method: str
    objective: str
    assumptions: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    status: str = "proposal"

    def __post_init__(self) -> None:
        for field_name in ("strategy_id", "name", "method", "objective"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise StrategyError(f"{field_name} must be a non-empty string.")
        if self.status not in {"proposal", "reviewed", "implemented", "rejected"}:
            raise StrategyError("Unsupported strategy status.")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["assumptions"] = list(self.assumptions)
        result["risks"] = list(self.risks)
        return result


def propose_strategy(payload: dict[str, Any]) -> LearningStrategy:
    """Validate a novel strategy description without executing its contents."""
    if not isinstance(payload, dict):
        raise StrategyError("Strategy proposal must be an object.")
    allowed = {"strategy_id", "name", "method", "objective", "assumptions", "risks"}
    unknown = set(payload) - allowed
    if unknown:
        raise StrategyError(f"Unknown strategy fields: {', '.join(sorted(unknown))}")
    for key in ("assumptions", "risks"):
        if key in payload and (
            not isinstance(payload[key], list)
            or any(not isinstance(item, str) for item in payload[key])
        ):
            raise StrategyError(f"{key} must be a list of strings.")
    return LearningStrategy(
        strategy_id=payload.get("strategy_id", ""),
        name=payload.get("name", ""),
        method=payload.get("method", ""),
        objective=payload.get("objective", ""),
        assumptions=tuple(payload.get("assumptions", [])),
        risks=tuple(payload.get("risks", [])),
    )


def select_strategy(
    strategies: Iterable[LearningStrategy],
    results: dict[str, dict[str, float]],
    *,
    metric: str,
    higher_is_better: bool = True,
) -> LearningStrategy:
    """Select only implemented strategies with a finite measured metric."""
    candidates = []
    for strategy in strategies:
        if strategy.status != "implemented":
            continue
        value = results.get(strategy.strategy_id, {}).get(metric)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            candidates.append((float(value), strategy.strategy_id, strategy))
    if not candidates:
        raise StrategyError("No implemented strategy has a measured result for this metric.")
    candidates.sort(key=lambda row: ((-row[0] if higher_is_better else row[0]), row[1]))
    return candidates[0][2]
