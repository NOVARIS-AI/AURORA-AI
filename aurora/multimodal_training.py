"""Deterministic task scheduler for AURORA's unified multimodal objectives.

The scheduler coordinates modality/task losses against the shared backbone.
It does not invent missing modality decoders or treat metadata-only media as
training payloads. Objective implementations are registered explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping

import torch


class MultimodalScheduleError(ValueError):
    pass


@dataclass(frozen=True)
class ObjectiveBatch:
    family: str
    task: str
    payload: Any
    provenance: Mapping[str, Any] = field(default_factory=dict)
    training_approved: bool = False


@dataclass(frozen=True)
class ObjectiveResult:
    family: str
    task: str
    loss: torch.Tensor
    weight: float
    metrics: Mapping[str, float] = field(default_factory=dict)


Objective = Callable[[ObjectiveBatch], torch.Tensor | tuple[torch.Tensor, Mapping[str, float]]]


class MultimodalObjectiveScheduler:
    """Weighted-fair deterministic scheduler with strict objective contracts."""

    def __init__(self, family_weights: Mapping[str, float] | None = None) -> None:
        self.family_weights: dict[str, float] = {}
        self.objectives: dict[tuple[str, str], Objective] = {}
        self._credits: dict[str, float] = {}
        for family, weight in (family_weights or {}).items():
            self.set_family_weight(family, weight)

    def set_family_weight(self, family: str, weight: float) -> None:
        if not isinstance(family, str) or not family.strip():
            raise MultimodalScheduleError("Family name must be non-empty.")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or weight <= 0:
            raise MultimodalScheduleError("Family weights must be finite positive numbers.")
        self.family_weights[family] = float(weight)
        self._credits.setdefault(family, 0.0)

    def register(self, family: str, task: str, objective: Objective, *, replace: bool = False) -> None:
        key = (family, task)
        if not all(isinstance(value, str) and value.strip() for value in key):
            raise MultimodalScheduleError("Objective family and task must be non-empty strings.")
        if not callable(objective):
            raise MultimodalScheduleError("Objective must be callable.")
        if key in self.objectives and not replace:
            raise MultimodalScheduleError(f"Objective already registered: {family}/{task}.")
        self.objectives[key] = objective
        self._credits.setdefault(family, 0.0)
        self.family_weights.setdefault(family, 1.0)

    @property
    def registered_objectives(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self.objectives))

    def _choose(self, available: list[ObjectiveBatch]) -> ObjectiveBatch:
        eligible = []
        for batch in available:
            if (batch.family, batch.task) not in self.objectives:
                continue
            if not batch.training_approved:
                raise MultimodalScheduleError(
                    f"Batch {batch.family}/{batch.task} is not approved for training."
                )
            eligible.append(batch)
        if not eligible:
            raise MultimodalScheduleError("No approved batches have registered objectives.")
        families = sorted({batch.family for batch in eligible})
        total = sum(self.family_weights.get(family, 1.0) for family in families)
        for family in families:
            self._credits[family] = self._credits.get(family, 0.0) + self.family_weights.get(family, 1.0) / total
        selected_family = max(families, key=lambda name: (self._credits[name], name))
        self._credits[selected_family] -= 1.0
        candidates = sorted((b for b in eligible if b.family == selected_family), key=lambda b: b.task)
        return candidates[0]

    def run_step(self, batches: list[ObjectiveBatch]) -> tuple[torch.Tensor, ObjectiveResult]:
        if not isinstance(batches, list) or not batches:
            raise MultimodalScheduleError("Provide a non-empty list of objective batches.")
        batch = self._choose(batches)
        output = self.objectives[(batch.family, batch.task)](batch)
        metrics: Mapping[str, float] = {}
        if isinstance(output, tuple):
            if len(output) != 2:
                raise MultimodalScheduleError("Objective tuple must contain (loss, metrics).")
            loss, metrics = output
        else:
            loss = output
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point():
            raise MultimodalScheduleError("Each objective must return a scalar floating-point tensor loss.")
        if not bool(torch.isfinite(loss.detach())):
            raise MultimodalScheduleError(f"Non-finite loss from {batch.family}/{batch.task}.")
        weight = self.family_weights.get(batch.family, 1.0)
        if not isinstance(metrics, Mapping):
            raise MultimodalScheduleError("Objective metrics must be a mapping.")
        clean_metrics = {}
        for name, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise MultimodalScheduleError(f"Invalid metric value: {name}.")
            clean_metrics[str(name)] = float(value)
        result = ObjectiveResult(batch.family, batch.task, loss, weight, clean_metrics)
        return loss * weight, result


def multimodal_optimizer_step(
    scheduler: MultimodalObjectiveScheduler,
    batches: list[ObjectiveBatch],
    optimizer: torch.optim.Optimizer,
    *,
    max_gradient_norm: float = 1.0,
) -> dict[str, Any]:
    """Execute one scheduled objective update and report auditable task metadata."""
    if not math.isfinite(max_gradient_norm) or max_gradient_norm <= 0:
        raise MultimodalScheduleError("max_gradient_norm must be finite and positive.")
    optimizer.zero_grad(set_to_none=True)
    weighted_loss, result = scheduler.run_step(batches)
    weighted_loss.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not parameters:
        optimizer.zero_grad(set_to_none=True)
        raise MultimodalScheduleError("Scheduled objective produced no parameter gradients.")
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_gradient_norm)
    if not bool(torch.isfinite(torch.as_tensor(norm))):
        optimizer.zero_grad(set_to_none=True)
        raise MultimodalScheduleError("Non-finite gradient norm; optimizer step aborted.")
    optimizer.step()
    return {"family": result.family, "task": result.task,
            "raw_loss": float(result.loss.detach().item()),
            "weighted_loss": float(weighted_loss.detach().item()),
            "family_weight": result.weight, "gradient_norm": float(torch.as_tensor(norm).item()),
            "metrics": dict(result.metrics)}
