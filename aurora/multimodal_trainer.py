"""Controlled optimiser steps for AURORA's registered multimodal objectives.

The trainer consumes tensors already produced from an AAIA-approved batch.
It does not load data, approve sources, decode media, or launch long-running jobs.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch
from torch import nn

from aurora.multimodal_objectives import OBJECTIVES, MultimodalObjectiveError


class MultimodalTrainingError(RuntimeError):
    """Raised when a multimodal optimisation step is unsafe or invalid."""


class AuroraMultimodalTrainer:
    """Apply finite, clipped optimiser steps to one or more registered objectives."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        parameters: Iterable[nn.Parameter] | None = None,
        *,
        max_grad_norm: float = 1.0,
    ) -> None:
        if not isinstance(max_grad_norm, (int, float)) or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be a finite positive number.")
        self.optimizer = optimizer
        if parameters is None:
            params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
        else:
            params = [p for p in parameters if p.requires_grad]
        # De-duplicate parameters while preserving their order.
        seen: set[int] = set()
        self.parameters = [p for p in params if not (id(p) in seen or seen.add(id(p)))]
        if not self.parameters:
            raise ValueError("At least one trainable parameter must be supplied.")
        self.max_grad_norm = float(max_grad_norm)
        self.step_count = 0

    def _apply(self, loss: torch.Tensor, *, objective: str) -> dict[str, float | int | str]:
        if loss.ndim != 0 or not loss.is_floating_point() or not torch.isfinite(loss):
            raise MultimodalTrainingError("Objective loss must be a finite scalar tensor.")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.parameters, self.max_grad_norm, error_if_nonfinite=True
            )
        except RuntimeError as exc:
            self.optimizer.zero_grad(set_to_none=True)
            raise MultimodalTrainingError(f"Non-finite gradient blocked the optimiser step: {exc}") from exc
        if not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise MultimodalTrainingError("Non-finite gradient norm blocked the optimiser step.")
        self.optimizer.step()
        self.step_count += 1
        return {
            "step": self.step_count,
            "objective": objective,
            "loss": float(loss.detach().item()),
            "gradient_norm": float(grad_norm.detach().item()),
        }

    def step_objective(
        self,
        objective: str,
        predictions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        targets: torch.Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, float | int | str]:
        """Compute and apply one registered loss; contrastive predictions are a pair."""
        if objective not in OBJECTIVES:
            raise MultimodalTrainingError(f"Unknown objective {objective!r}; choose a registered objective.")
        try:
            if objective == "paired_contrastive":
                if not isinstance(predictions, tuple) or len(predictions) != 2 or targets is not None:
                    raise MultimodalTrainingError(
                        "paired_contrastive expects (left_features, right_features) and no targets."
                    )
                loss = OBJECTIVES[objective](*predictions, **kwargs)
            else:
                if isinstance(predictions, tuple) or targets is None:
                    raise MultimodalTrainingError(f"{objective} expects predictions and targets.")
                loss = OBJECTIVES[objective](predictions, targets, **kwargs)
        except MultimodalObjectiveError:
            raise
        return self._apply(loss, objective=objective)

    def step_weighted_losses(
        self,
        losses: Mapping[str, torch.Tensor],
        weights: Mapping[str, float],
    ) -> dict[str, float | int | str]:
        """Apply a single update from a configured mixture of already-computed task losses."""
        if not losses or set(losses) != set(weights):
            raise MultimodalTrainingError("losses and weights must contain the same non-empty objective names.")
        total: torch.Tensor | None = None
        details: dict[str, float] = {}
        for name, loss in losses.items():
            weight = weights[name]
            if name not in OBJECTIVES:
                raise MultimodalTrainingError(f"Unknown objective {name!r}.")
            if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
                raise MultimodalTrainingError(f"Weight for {name} must be finite and non-negative.")
            if loss.ndim != 0 or not loss.is_floating_point() or not torch.isfinite(loss):
                raise MultimodalTrainingError(f"Loss for {name} must be a finite scalar tensor.")
            details[name] = float(loss.detach().item())
            weighted = loss * float(weight)
            total = weighted if total is None else total + weighted
        if total is None or not any(weights.values()):
            raise MultimodalTrainingError("At least one objective weight must be positive.")
        result = self._apply(total, objective="weighted_multimodal")
        result["task_losses"] = details
        return result
