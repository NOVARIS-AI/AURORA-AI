"""Composable multi-objective loss orchestration for AURORA.

This combines losses produced by real task heads; it does not fabricate task
outputs or imply that every modality head/dataset already exists.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn


class ObjectiveMixerError(ValueError):
    """Invalid objective names, weights, or loss tensors."""


class ObjectiveMixer(nn.Module):
    """Combine heterogeneous task losses with fixed or epoch-ramped weights.

    Each configured objective has a non-negative base weight. Optional warmup
    epochs ramp that objective linearly from zero to its base weight. Missing
    objectives are permitted for sparse task batches; at least one positively
    weighted objective must be supplied on each call.
    """

    def __init__(
        self,
        weights: Mapping[str, float],
        *,
        warmup_epochs: Mapping[str, int] | None = None,
        normalize_active_weights: bool = True,
    ) -> None:
        super().__init__()
        if not weights or any(not name.strip() for name in weights):
            raise ObjectiveMixerError("At least one named objective weight is required.")
        for name, weight in weights.items():
            if not math.isfinite(weight) or weight < 0:
                raise ObjectiveMixerError(f"Weight for {name!r} must be finite and non-negative.")
        warmup_epochs = dict(warmup_epochs or {})
        unknown = set(warmup_epochs) - set(weights)
        if unknown:
            raise ObjectiveMixerError(f"Warmup configured for unknown objectives: {sorted(unknown)}.")
        if any(not isinstance(value, int) or value < 0 for value in warmup_epochs.values()):
            raise ObjectiveMixerError("Warmup epochs must be non-negative integers.")
        self.names = tuple(weights)
        self.register_buffer(
            "base_weights",
            torch.tensor([float(weights[name]) for name in self.names], dtype=torch.float32),
        )
        self.warmup_epochs = {name: warmup_epochs.get(name, 0) for name in self.names}
        self.normalize_active_weights = normalize_active_weights

    def effective_weights(self, epoch: int) -> dict[str, float]:
        if not isinstance(epoch, int) or epoch < 0:
            raise ObjectiveMixerError("epoch must be a non-negative integer.")
        result = {}
        for index, name in enumerate(self.names):
            warmup = self.warmup_epochs[name]
            ramp = 1.0 if warmup == 0 else min(1.0, epoch / warmup)
            result[name] = float(self.base_weights[index].item()) * ramp
        return result

    def forward(
        self,
        losses: Mapping[str, torch.Tensor],
        *,
        epoch: int = 0,
    ) -> dict[str, object]:
        unknown = set(losses) - set(self.names)
        if unknown:
            raise ObjectiveMixerError(f"Losses supplied for unconfigured objectives: {sorted(unknown)}.")
        if not losses:
            raise ObjectiveMixerError("At least one objective loss must be supplied.")
        weights = self.effective_weights(epoch)
        active = {}
        reference = None
        for name, loss in losses.items():
            if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
                raise ObjectiveMixerError(f"Loss {name!r} must be a scalar tensor.")
            if not loss.is_floating_point() or not torch.isfinite(loss).all():
                raise ObjectiveMixerError(f"Loss {name!r} must be finite and floating point.")
            if reference is None:
                reference = loss
            elif loss.device != reference.device:
                raise ObjectiveMixerError("All objective losses must be on the same device.")
            if weights[name] > 0:
                active[name] = loss
        if not active:
            raise ObjectiveMixerError("No supplied objective has a positive effective weight.")
        denominator = sum(weights[name] for name in active) if self.normalize_active_weights else 1.0
        total = sum(
            (loss * (weights[name] / denominator) for name, loss in active.items()),
            start=reference.new_zeros(()),
        )
        return {
            "loss": total,
            "weighted_losses": {
                name: loss * (weights[name] / denominator)
                for name, loss in active.items()
            },
            "effective_weights": {
                name: weights[name] / denominator for name in active
            },
        }
