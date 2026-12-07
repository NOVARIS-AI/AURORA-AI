"""Unified task-head execution and optimization for AURORA's multi-objective model.

Task modules own their modality-specific forward pass and loss construction.
This coordinator executes whichever approved task batches are present and
combines their scalar losses through ObjectiveMixer.
"""
from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from aurora.objective_mixer import ObjectiveMixer, ObjectiveMixerError


class MultiObjectiveTrainingError(ValueError):
    """Invalid task batch or task-head output."""


class MultiObjectiveLearner(nn.Module):
    """Register independently implemented task heads under one optimizer.

    A task module receives its batch payload and returns either a scalar loss
    tensor or a mapping containing a scalar 'loss' and optional scalar metrics.
    Task names must match ObjectiveMixer's configured objective names.
    """

    def __init__(
        self,
        task_modules: Mapping[str, nn.Module],
        mixer: ObjectiveMixer,
    ) -> None:
        super().__init__()
        if not task_modules or any(not name.strip() for name in task_modules):
            raise MultiObjectiveTrainingError("At least one named task module is required.")
        if set(task_modules) - set(mixer.names):
            raise MultiObjectiveTrainingError("Every task module must have a configured mixer objective.")
        self.task_modules = nn.ModuleDict(dict(task_modules))
        self.mixer = mixer

    def forward(
        self,
        task_batches: Mapping[str, Any],
        *,
        epoch: int = 0,
    ) -> dict[str, Any]:
        if not task_batches:
            raise MultiObjectiveTrainingError("A task batch must contain at least one task.")
        unknown = sorted(set(task_batches) - set(self.task_modules))
        if unknown:
            raise MultiObjectiveTrainingError(f"No task module registered for: {unknown}.")
        losses: dict[str, torch.Tensor] = {}
        metrics: dict[str, dict[str, torch.Tensor]] = {}
        for name, payload in task_batches.items():
            output = self.task_modules[name](payload)
            if isinstance(output, torch.Tensor):
                loss = output
                task_metrics = {}
            elif isinstance(output, Mapping) and "loss" in output:
                loss = output["loss"]
                task_metrics = {
                    key: value for key, value in output.items()
                    if key != "loss" and isinstance(value, torch.Tensor) and value.numel() == 1
                }
            else:
                raise MultiObjectiveTrainingError(
                    f"Task {name!r} must return a scalar loss or a mapping with 'loss'."
                )
            if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
                raise MultiObjectiveTrainingError(f"Task {name!r} loss must be a scalar tensor.")
            if not loss.is_floating_point() or not torch.isfinite(loss).all():
                raise MultiObjectiveTrainingError(f"Task {name!r} loss must be finite and floating point.")
            losses[name] = loss
            metrics[name] = task_metrics
        try:
            mixed = self.mixer(losses, epoch=epoch)
        except ObjectiveMixerError as exc:
            raise MultiObjectiveTrainingError(str(exc)) from exc
        return {
            **mixed,
            "task_losses": losses,
            "task_metrics": metrics,
        }


def run_multi_objective_epoch(
    model: MultiObjectiveLearner,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: torch.device,
    epoch: int,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_accumulation: int = 1,
    gradient_clip: float = 1.0,
) -> dict[str, Any]:
    if gradient_accumulation < 1 or not math.isfinite(gradient_clip) or gradient_clip <= 0:
        raise ValueError("gradient_accumulation and gradient_clip must be positive.")
    previous_mode = model.training
    model.to(device)
    model.train(optimizer is not None)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    batch_count = 0
    pending = 0
    total_loss = 0.0
    task_totals: dict[str, float] = {}
    try:
        for batch in batches:
            if optimizer is None:
                with torch.no_grad():
                    output = model(batch, epoch=epoch)
            else:
                output = model(batch, epoch=epoch)
                (output["loss"] / gradient_accumulation).backward()
                pending += 1
                if pending == gradient_accumulation:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
            total_loss += float(output["loss"].detach().item())
            for name, loss in output["task_losses"].items():
                task_totals[name] = task_totals.get(name, 0.0) + float(loss.detach().item())
            batch_count += 1
        if optimizer is not None and pending:
            scale = gradient_accumulation / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    finally:
        model.train(previous_mode)
    if batch_count == 0:
        raise MultiObjectiveTrainingError("The multi-objective data iterator yielded no batches.")
    return {
        "loss": total_loss / batch_count,
        "task_losses": {name: value / batch_count for name, value in task_totals.items()},
        "batches": batch_count,
        "optimizer_steps": math.ceil(batch_count / gradient_accumulation) if optimizer is not None else 0,
    }


def train_multi_objective(
    model: MultiObjectiveLearner,
    *,
    train_batches: Callable[[], Iterable[Mapping[str, Any]]],
    validation_batches: Callable[[], Iterable[Mapping[str, Any]]],
    epochs: int,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.05,
    gradient_accumulation: int = 1,
    gradient_clip: float = 1.0,
    device_name: str = "auto",
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train all supplied task heads together; no data is downloaded or approved."""
    if epochs < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("epochs/learning_rate must be positive and weight_decay non-negative.")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history = []
    for epoch in range(1, epochs + 1):
        train = run_multi_objective_epoch(
            model, train_batches(), device=device, epoch=epoch,
            optimizer=optimizer, gradient_accumulation=gradient_accumulation,
            gradient_clip=gradient_clip,
        )
        validation = run_multi_objective_epoch(
            model, validation_batches(), device=device, epoch=epoch,
        )
        history.append({"epoch": epoch, "train": train, "validation": validation})
        if checkpoint_path is not None:
            destination = Path(checkpoint_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                prefix=destination.name, suffix=".tmp", dir=destination.parent
            )
            os.close(fd)
            try:
                torch.save({
                    "format": "aurora_multi_objective_v1",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                    "config": {
                        "epochs": epochs,
                        "learning_rate": learning_rate,
                        "weight_decay": weight_decay,
                        "gradient_accumulation": gradient_accumulation,
                        "gradient_clip": gradient_clip,
                    },
                }, temporary)
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return {
        "status": "completed",
        "epochs_completed": epochs,
        "device": str(device),
        "history": history,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "claim": "multi_objective_task_head_training_not_full_foundation_pretraining",
    }
