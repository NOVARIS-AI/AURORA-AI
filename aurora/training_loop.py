"""Generic, controlled training/evaluation loop for approved AURORA tensor batches."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn


class TrainingLoopError(RuntimeError):
    """Raised when a training or validation epoch cannot be completed safely."""


def _mean_finite(values: list[float], label: str) -> float:
    if not values:
        raise TrainingLoopError(f"{label} produced no batches.")
    if any(not math.isfinite(value) for value in values):
        raise TrainingLoopError(f"{label} produced a non-finite metric.")
    return sum(values) / len(values)


def _atomic_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    validation_loss: float,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
    }
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return digest


def fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_batches: Iterable[Any] | Callable[[], Iterable[Any]],
    validation_batches: Iterable[Any] | Callable[[], Iterable[Any]],
    *,
    compute_loss: Callable[[nn.Module, Any], torch.Tensor],
    epochs: int,
    max_grad_norm: float = 1.0,
    patience: int = 3,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train with held-out validation, clipping, early stopping, and best checkpoint.

    Callers are responsible for supplying only AAIA-approved training batches and
    validation batches from the verified source-isolated split. The loop cannot
    establish rights or provenance on its own.
    """
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive integers.")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive.")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise TrainingLoopError("Model has no trainable parameters.")
    history: list[dict[str, float | int]] = []
    best_validation = math.inf
    best_epoch = 0
    stale_epochs = 0
    best_checkpoint_sha256: str | None = None
    best_model_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        epoch_train_batches = train_batches() if callable(train_batches) else train_batches
        for batch in epoch_train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model, batch)
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point() or not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                raise TrainingLoopError("compute_loss must return a finite scalar floating-point tensor.")
            loss.backward()
            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
            except RuntimeError as exc:
                optimizer.zero_grad(set_to_none=True)
                raise TrainingLoopError(f"Non-finite gradients blocked training: {exc}") from exc
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                raise TrainingLoopError("Non-finite gradient norm blocked training.")
            optimizer.step()
            train_losses.append(float(loss.detach().item()))

        train_mean = _mean_finite(train_losses, "training epoch")
        model.eval()
        validation_losses: list[float] = []
        with torch.no_grad():
            epoch_validation_batches = validation_batches() if callable(validation_batches) else validation_batches
            for batch in epoch_validation_batches:
                loss = compute_loss(model, batch)
                if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point() or not torch.isfinite(loss):
                    raise TrainingLoopError("Validation compute_loss must return a finite scalar floating-point tensor.")
                validation_losses.append(float(loss.item()))
        validation_mean = _mean_finite(validation_losses, "validation epoch")
        history.append({
            "epoch": epoch,
            "train_loss": train_mean,
            "validation_loss": validation_mean,
        })

        if validation_mean < best_validation:
            best_validation = validation_mean
            best_epoch = epoch
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
            if checkpoint_path is not None:
                best_checkpoint_sha256 = _atomic_checkpoint(
                    Path(checkpoint_path), model=model, optimizer=optimizer,
                    epoch=epoch, train_loss=train_mean, validation_loss=validation_mean,
                )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return {
        "status": "completed",
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation,
        "history": history,
        "checkpoint_sha256": best_checkpoint_sha256,
        "training_started": True,
        "note": "This loop records optimisation results; callers must retain AAIA and split verification reports with the experiment.",
    }
