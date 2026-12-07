"""Runnable training loop for AURORA's experimental predictive-video learner.

Batches are supplied by a trusted dataset adapter as mappings containing:
context_frames, target_frames, context_timestamps_seconds,
target_timestamps_seconds, and optional target_mask. This module deliberately
does not download, decode, or approve datasets.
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

from aurora.predictive_video import VideoPredictiveLearner


_REQUIRED = (
    "context_frames",
    "target_frames",
    "context_timestamps_seconds",
    "target_timestamps_seconds",
)


class PredictiveVideoTrainingError(ValueError):
    """Raised when a predictive-video training run is invalid."""


def _prepare_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    missing = [key for key in _REQUIRED if key not in batch]
    if missing:
        raise PredictiveVideoTrainingError(f"Video batch is missing required fields: {missing}.")
    prepared: dict[str, torch.Tensor] = {}
    for key in (*_REQUIRED, "target_mask"):
        value = batch.get(key)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise PredictiveVideoTrainingError(f"Batch field {key} must be a torch.Tensor.")
        prepared[key] = value.to(device=device)
    return prepared


def _forward(model: VideoPredictiveLearner, batch: Mapping[str, torch.Tensor]):
    return model(
        batch["context_frames"],
        batch["target_frames"],
        context_timestamps_seconds=batch["context_timestamps_seconds"],
        target_timestamps_seconds=batch["target_timestamps_seconds"],
        target_mask=batch.get("target_mask"),
    )


def run_predictive_video_epoch(
    model: VideoPredictiveLearner,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_accumulation: int = 1,
    gradient_clip: float = 1.0,
    max_batches: int | None = None,
) -> dict[str, float | int]:
    """Run one train or evaluation epoch and return sample-weighted metrics.

    The optimizer is omitted for evaluation. Gradient accumulation handles a
    final incomplete group without silently reducing its effective gradient.
    """
    if gradient_accumulation < 1 or gradient_clip <= 0:
        raise ValueError("gradient_accumulation and gradient_clip must be positive.")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive when supplied.")
    training = optimizer is not None
    previous_mode = model.training
    model.to(device)
    model.train(training)
    optimizer.zero_grad(set_to_none=True) if training else None
    total_loss = 0.0
    batches_seen = 0
    tokens_seen = 0
    pending = 0
    try:
        for raw_batch in batches:
            if max_batches is not None and batches_seen >= max_batches:
                break
            batch = _prepare_batch(raw_batch, device)
            if training:
                output = _forward(model, batch)
                if not torch.isfinite(output.loss):
                    raise PredictiveVideoTrainingError("Non-finite predictive-video training loss.")
                (output.loss / gradient_accumulation).backward()
                pending += 1
                if pending == gradient_accumulation:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
            else:
                with torch.no_grad():
                    output = _forward(model, batch)
                if not torch.isfinite(output.loss):
                    raise PredictiveVideoTrainingError("Non-finite predictive-video evaluation loss.")
            total_loss += float(output.loss.detach().item())
            batches_seen += 1
            tokens_seen += int(output.target_latents.shape[0] * output.target_latents.shape[1])
        if training and pending:
            # Undo division by the configured accumulation size for the short final group.
            scale = gradient_accumulation / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    finally:
        model.train(previous_mode)
    if batches_seen == 0:
        raise PredictiveVideoTrainingError("The video data iterator yielded no batches.")
    return {
        "loss": total_loss / batches_seen,
        "batches": batches_seen,
        "target_tokens": tokens_seen,
        "optimizer_steps": math.ceil(batches_seen / gradient_accumulation) if training else 0,
    }


def train_predictive_video(
    model: VideoPredictiveLearner,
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
    """Train/evaluate the video learner with reproducible epoch-level reporting.

    Factories are used so each epoch receives a fresh data iterator. Only model
    weights and run metadata are saved; dataset licensing remains external.
    """
    if epochs < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("epochs/learning_rate must be positive and weight_decay non-negative.")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = run_predictive_video_epoch(
            model, train_batches(), device=device, optimizer=optimizer,
            gradient_accumulation=gradient_accumulation,
            gradient_clip=gradient_clip,
        )
        validation_metrics = run_predictive_video_epoch(
            model, validation_batches(), device=device,
        )
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        })
        if checkpoint_path is not None:
            destination = Path(checkpoint_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(
                prefix=destination.name, suffix=".tmp", dir=destination.parent
            )
            os.close(fd)
            try:
                torch.save({
                    "format": "aurora_predictive_video_v1",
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
        "training_claim": "experimental_pathway_training_only_not_foundation_model_pretraining",
    }
