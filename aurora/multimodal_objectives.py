"""Validated learning objectives for AURORA's multimodal research model.

These losses are task primitives, not a claim that datasets or task heads exist.
Callers must construct predictions with the appropriate encoders/backbone and
supply AAIA-approved, correctly paired targets.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


class MultimodalObjectiveError(ValueError):
    """Raised when objective tensors or supervision are invalid."""


def _same_batch(predictions: torch.Tensor, targets: torch.Tensor) -> None:
    if predictions.ndim < 2 or targets.ndim < 2:
        raise MultimodalObjectiveError("predictions and targets must include batch and feature dimensions.")
    if predictions.size(0) < 1:
        raise MultimodalObjectiveError("A multimodal objective requires a non-empty batch.")
    if not predictions.is_floating_point() or not targets.is_floating_point():
        raise MultimodalObjectiveError("predictions and targets must be floating-point tensors.")
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise MultimodalObjectiveError("predictions and targets must contain only finite values.")


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor, *, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Causal byte-token cross entropy with optional [B,S] validity mask."""
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or targets.dtype != torch.long:
        raise MultimodalObjectiveError("logits must be [B,S,V] and targets must be [B,S] long.")
    if logits.size(0) < 1 or logits.size(1) < 1:
        raise MultimodalObjectiveError("next-token batches and sequences must be non-empty.")
    if not torch.isfinite(logits).all():
        raise MultimodalObjectiveError("logits must contain only finite values.")
    losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
    if token_mask is None:
        return losses.mean()
    if token_mask.shape != targets.shape or token_mask.dtype != torch.bool:
        raise MultimodalObjectiveError("token_mask must be boolean [B,S].")
    valid = token_mask.reshape(-1)
    if not valid.any():
        raise MultimodalObjectiveError("token_mask must select at least one target.")
    return losses[valid].mean()


def symmetric_contrastive_loss(
    left_features: torch.Tensor,
    right_features: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric in-batch InfoNCE for correctly paired image/text or audio/text data."""
    _same_batch(left_features, right_features)
    if left_features.ndim != 2 or right_features.ndim != 2:
        raise MultimodalObjectiveError("contrastive features must be [B,D] pooled vectors.")
    if left_features.size(0) < 2:
        raise MultimodalObjectiveError("contrastive learning requires at least two paired examples.")
    if left_features.size(0) != right_features.size(0):
        raise MultimodalObjectiveError("paired modalities must have equal batch sizes.")
    if left_features.size(1) != right_features.size(1):
        raise MultimodalObjectiveError("paired modalities must share a projected feature width.")
    if not isinstance(temperature, (int, float)) or not 0.001 <= temperature <= 1.0:
        raise MultimodalObjectiveError("temperature must be between 0.001 and 1.0.")
    left = F.normalize(left_features, dim=-1)
    right = F.normalize(right_features, dim=-1)
    scores = left @ right.transpose(0, 1) / float(temperature)
    labels = torch.arange(scores.size(0), device=scores.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.transpose(0, 1), labels)) / 2


def feature_reconstruction_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked mean-square feature reconstruction for audio/vision/structured signals."""
    _same_batch(predictions, targets)
    if predictions.shape != targets.shape:
        raise MultimodalObjectiveError("reconstruction predictions and targets must have identical shapes.")
    squared = (predictions - targets).pow(2)
    if mask is None:
        return squared.mean()
    if mask.dtype != torch.bool:
        raise MultimodalObjectiveError("reconstruction mask must be boolean.")
    try:
        expanded = torch.broadcast_to(mask, squared.shape)
    except RuntimeError as exc:
        raise MultimodalObjectiveError("reconstruction mask must broadcast to prediction shape.") from exc
    if not expanded.any():
        raise MultimodalObjectiveError("reconstruction mask must select at least one value.")
    return squared[expanded].mean()


def temporal_order_loss(logits: torch.Tensor, order_labels: torch.Tensor) -> torch.Tensor:
    """Classify a sampled clip's temporal-order label."""
    if logits.ndim != 2 or order_labels.shape != (logits.size(0),) or order_labels.dtype != torch.long:
        raise MultimodalObjectiveError("temporal logits must be [B,C] and labels [B] long.")
    if logits.size(0) < 1 or logits.size(1) < 2:
        raise MultimodalObjectiveError("temporal-order classification needs a non-empty batch and >=2 classes.")
    if not torch.isfinite(logits).all():
        raise MultimodalObjectiveError("temporal logits must be finite.")
    return F.cross_entropy(logits, order_labels)


def graph_link_prediction_loss(logits: torch.Tensor, labels: torch.Tensor, *, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Binary edge-existence objective over explicitly sampled candidate edges."""
    if logits.shape != labels.shape or logits.ndim != 2:
        raise MultimodalObjectiveError("edge logits and labels must have matching [B,E] shapes.")
    if logits.size(0) < 1 or logits.size(1) < 1:
        raise MultimodalObjectiveError("edge prediction batches must be non-empty.")
    if not logits.is_floating_point() or not labels.is_floating_point():
        raise MultimodalObjectiveError("edge logits and labels must be floating-point tensors.")
    if not torch.isfinite(logits).all() or not torch.isfinite(labels).all():
        raise MultimodalObjectiveError("edge logits and labels must be finite.")
    if ((labels < 0) | (labels > 1)).any():
        raise MultimodalObjectiveError("edge labels must be in [0,1].")
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if mask is None:
        return losses.mean()
    if mask.shape != logits.shape or mask.dtype != torch.bool:
        raise MultimodalObjectiveError("edge mask must be boolean [B,E].")
    if not mask.any():
        raise MultimodalObjectiveError("edge mask must select at least one candidate.")
    return losses[mask].mean()


OBJECTIVES = {
    "next_token": next_token_loss,
    "paired_contrastive": symmetric_contrastive_loss,
    "feature_reconstruction": feature_reconstruction_loss,
    "temporal_order": temporal_order_loss,
    "graph_link_prediction": graph_link_prediction_loss,
}


def latent_prediction_loss(
    predictions: torch.Tensor,
    target_latents: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    normalize_targets: bool = True,
) -> torch.Tensor:
    """JEPA-style prediction in representation space with a stop-gradient target branch.

    Each prediction is aligned with the target latent at the same batch/time
    position. The target branch is detached so gradients update the context
    encoder/predictor path, not the target representation supplied here.
    This is a loss primitive, not a complete V-JEPA implementation.
    """
    _same_batch(predictions, target_latents)
    if predictions.ndim != 3 or target_latents.ndim != 3:
        raise MultimodalObjectiveError("latent prediction tensors must be [B,T,D].")
    if predictions.shape != target_latents.shape:
        raise MultimodalObjectiveError("predictions and target latents must have identical [B,T,D] shapes.")
    targets = target_latents.detach()
    if normalize_targets:
        targets = F.layer_norm(targets, (targets.size(-1),))
        predictions = F.layer_norm(predictions, (predictions.size(-1),))
    errors = (predictions - targets).pow(2).mean(dim=-1)
    if mask is None:
        return errors.mean()
    if mask.shape != errors.shape or mask.dtype != torch.bool:
        raise MultimodalObjectiveError("latent prediction mask must be boolean [B,T].")
    if not mask.any():
        raise MultimodalObjectiveError("latent prediction mask must select at least one target position.")
    return errors[mask].mean()


OBJECTIVES["latent_prediction"] = latent_prediction_loss


def biological_sequence_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Categorical biological-alphabet prediction with explicit padding mask."""
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or targets.dtype != torch.long:
        raise MultimodalObjectiveError("biological logits must be [B,S,V] and targets [B,S] long.")
    if logits.size(0) < 1 or logits.size(1) < 1 or not torch.isfinite(logits).all():
        raise MultimodalObjectiveError("biological logits must be non-empty and finite.")
    if targets.numel() and ((targets >= logits.size(-1)) | (targets < 0)).any():
        if not (targets == ignore_index).logical_or((targets >= 0) & (targets < logits.size(-1))).all():
            raise MultimodalObjectiveError("biological target token is outside the configured alphabet.")
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
        ignore_index=ignore_index, reduction="none",
    )
    valid = targets.reshape(-1) != ignore_index
    if token_mask is not None:
        if token_mask.shape != targets.shape or token_mask.dtype != torch.bool:
            raise MultimodalObjectiveError("biological token_mask must be boolean [B,S].")
        valid = valid & token_mask.reshape(-1)
    if not valid.any():
        raise MultimodalObjectiveError("biological sequence batch contains no valid target tokens.")
    return losses[valid].mean()


def point_cloud_chamfer_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_points: int = 2048,
) -> torch.Tensor:
    """Symmetric squared Chamfer distance for bounded [B,N,3] point clouds."""
    if predictions.ndim != 3 or targets.ndim != 3 or predictions.size(-1) != 3 or targets.size(-1) != 3:
        raise MultimodalObjectiveError("point clouds must have shape [B,N,3].")
    if predictions.size(0) != targets.size(0) or predictions.size(0) < 1:
        raise MultimodalObjectiveError("point clouds must have matching non-empty batches.")
    if predictions.size(1) < 1 or targets.size(1) < 1:
        raise MultimodalObjectiveError("point clouds must contain at least one point.")
    if predictions.size(1) > max_points or targets.size(1) > max_points:
        raise MultimodalObjectiveError(f"point clouds are bounded to {max_points} points per set.")
    _same_batch(predictions, targets)
    distances = torch.cdist(predictions.float(), targets.float(), p=2).pow(2)
    return distances.min(dim=2).values.mean() + distances.min(dim=1).values.mean()


OBJECTIVES["biological_sequence"] = biological_sequence_loss
OBJECTIVES["point_cloud_chamfer"] = point_cloud_chamfer_loss
