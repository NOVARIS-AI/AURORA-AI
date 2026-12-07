"""Joint multimodal training primitives for AURORA's open-world modality lanes.

The runtime accepts any registered modality encoder that returns EncodedModality.
It does not assume a closed list of modalities and does not claim that an
unimplemented decoder or data adapter exists.
"""
from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from aurora.multimodal_adapters import EncodedModality, ModalityAdapterError


class JointMultimodalError(ValueError):
    """Invalid joint multimodal batch or training configuration."""


class ModalityProjection(nn.Module):
    """Map any modality's shared-width token sequence into an alignment space."""

    def __init__(self, hidden_size: int, projection_size: int) -> None:
        super().__init__()
        if min(hidden_size, projection_size) < 1:
            raise ValueError("Projection dimensions must be positive.")
        self.norm = nn.LayerNorm(hidden_size)
        self.projection = nn.Linear(hidden_size, projection_size, bias=False)

    def forward(self, encoded: EncodedModality) -> torch.Tensor:
        tokens = encoded.embeddings
        if tokens.ndim != 3 or tokens.shape[-1] != self.norm.normalized_shape[0]:
            raise JointMultimodalError("Encoded modality must be [B,T,hidden_size].")
        mask = encoded.attention_mask
        if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
            raise JointMultimodalError("Encoded modality attention mask must be boolean [B,T].")
        if not mask.any(dim=1).all():
            raise JointMultimodalError("Each modality sample must contain at least one valid token.")
        projected = self.projection(self.norm(tokens))
        weights = mask.unsqueeze(-1).to(projected.dtype)
        pooled = (projected * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        return F.normalize(pooled, dim=-1)


def symmetric_contrastive_loss(
    first: torch.Tensor, second: torch.Tensor, *, temperature: float = 0.07
) -> torch.Tensor:
    """Symmetric in-batch cross-modal InfoNCE; rows must be paired examples."""
    if first.ndim != 2 or second.shape != first.shape or first.shape[0] < 2:
        raise JointMultimodalError("Paired embeddings must have identical [B,D] shapes with B >= 2.")
    if not first.is_floating_point() or not second.is_floating_point():
        raise JointMultimodalError("Paired embeddings must be floating point.")
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise JointMultimodalError("Paired embeddings must be finite.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise JointMultimodalError("temperature must be finite and positive.")
    logits = first @ second.transpose(0, 1) / temperature
    labels = torch.arange(first.shape[0], device=first.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


class JointMultimodalLearner(nn.Module):
    """Open-world encoder registry plus pairwise semantic alignment objective.

    Each modality encoder is a module returning EncodedModality. Batch values
    are the exact tensor arguments expected by that encoder, or tuples of
    positional arguments, or dictionaries of keyword arguments.
    """

    def __init__(
        self,
        encoders: Mapping[str, nn.Module],
        *,
        hidden_size: int,
        projection_size: int = 256,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if len(encoders) < 2 or any(not key.strip() for key in encoders):
            raise ValueError("At least two named modality encoders are required.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        self.encoders = nn.ModuleDict(dict(encoders))
        self.projections = nn.ModuleDict({
            name: ModalityProjection(hidden_size, projection_size)
            for name in encoders
        })
        self.temperature = temperature

    @staticmethod
    def _encode(encoder: nn.Module, inputs: Any) -> EncodedModality:
        if isinstance(inputs, Mapping):
            result = encoder(**inputs)
        elif isinstance(inputs, tuple):
            result = encoder(*inputs)
        else:
            result = encoder(inputs)
        if not isinstance(result, EncodedModality):
            raise JointMultimodalError("Every modality encoder must return EncodedModality.")
        return result

    def forward(self, modality_inputs: Mapping[str, Any]) -> dict[str, Any]:
        names = sorted(modality_inputs)
        unknown = sorted(set(names) - set(self.encoders))
        if unknown:
            raise JointMultimodalError(f"No encoder registered for modalities: {unknown}.")
        if len(names) < 2:
            raise JointMultimodalError("A joint batch must contain at least two modalities.")
        embeddings: dict[str, torch.Tensor] = {}
        for name in names:
            encoded = self._encode(self.encoders[name], modality_inputs[name])
            embeddings[name] = self.projections[name](encoded)
        batch_sizes = {value.shape[0] for value in embeddings.values()}
        if len(batch_sizes) != 1:
            raise JointMultimodalError("All paired modalities must have the same batch size.")
        losses = {
            f"{left}__{right}": symmetric_contrastive_loss(
                embeddings[left], embeddings[right], temperature=self.temperature
            )
            for index, left in enumerate(names)
            for right in names[index + 1:]
        }
        total = torch.stack(list(losses.values())).mean()
        return {"loss": total, "pair_losses": losses, "embeddings": embeddings}


def run_joint_multimodal_epoch(
    model: JointMultimodalLearner,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_accumulation: int = 1,
    gradient_clip: float = 1.0,
) -> dict[str, float | int]:
    if gradient_accumulation < 1 or gradient_clip <= 0:
        raise ValueError("gradient_accumulation and gradient_clip must be positive.")
    was_training = model.training
    model.to(device)
    model.train(optimizer is not None)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    pending = 0
    try:
        for batch in batches:
            if optimizer is None:
                with torch.no_grad():
                    output = model(batch)
            else:
                output = model(batch)
                if not torch.isfinite(output["loss"]):
                    raise JointMultimodalError("Non-finite joint multimodal loss.")
                (output["loss"] / gradient_accumulation).backward()
                pending += 1
                if pending == gradient_accumulation:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
            losses.append(float(output["loss"].detach().item()))
        if optimizer is not None and pending:
            scale = gradient_accumulation / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    finally:
        model.train(was_training)
    if not losses:
        raise JointMultimodalError("The multimodal data iterator yielded no batches.")
    return {"loss": sum(losses) / len(losses), "batches": len(losses)}


def train_joint_multimodal(
    model: JointMultimodalLearner,
    *,
    train_batches: Callable[[], Iterable[Mapping[str, Any]]],
    validation_batches: Callable[[], Iterable[Mapping[str, Any]]],
    epochs: int,
    device_name: str = "auto",
    learning_rate: float = 1e-4,
    gradient_accumulation: int = 1,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    if epochs < 1 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive.")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        train = run_joint_multimodal_epoch(
            model, train_batches(), device=device, optimizer=optimizer,
            gradient_accumulation=gradient_accumulation,
        )
        validation = run_joint_multimodal_epoch(
            model, validation_batches(), device=device,
        )
        history.append({"epoch": epoch, "train": train, "validation": validation})
        if checkpoint_path is not None:
            destination = Path(checkpoint_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
            os.close(fd)
            try:
                torch.save({
                    "format": "aurora_joint_multimodal_v1",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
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
        "claim": "experimental_paired_modality_alignment_not_full_multimodal_pretraining",
    }
