"""Task-shaped differentiable losses for AURORA's shared multimodal backbone.

These functions consume already-decoded model tensors. They never fetch assets,
infer training permission, or turn metadata-only references into supervision.
"""
from __future__ import annotations
import math
from typing import Any, Mapping
import torch
from torch.nn import functional as F
from aurora.cross_modal_fusion import symmetric_cross_modal_alignment_loss


class ObjectiveError(ValueError):
    """Raised when prediction/target tensors violate a task contract."""


def _tensor(value: Any, name: str, *, floating: bool | None = None) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ObjectiveError(f"{name} must be a torch.Tensor.")
    if floating is True and not value.is_floating_point():
        raise ObjectiveError(f"{name} must be floating-point.")
    if floating is False and value.is_floating_point():
        raise ObjectiveError(f"{name} must use an integer or boolean dtype.")
    if value.numel() == 0:
        raise ObjectiveError(f"{name} cannot be empty.")
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise ObjectiveError(f"{name} must contain only finite values.")
    return value


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    if not isinstance(mask, torch.Tensor):
        raise ObjectiveError("mask must be a tensor.")
    normalized = mask.to(device=values.device, dtype=torch.bool)
    # Treat [B,S] as a per-token mask for [B,S,C], and similarly for any
    # leading-dimension mask; this is the natural convention for node/frame masks.
    if normalized.ndim < values.ndim and tuple(normalized.shape) == tuple(values.shape[:normalized.ndim]):
        normalized = normalized.reshape(*normalized.shape, *([1] * (values.ndim - normalized.ndim)))
    try:
        expanded = torch.broadcast_to(normalized, values.shape)
    except RuntimeError as exc:
        raise ObjectiveError("mask must be broadcastable to the loss tensor.") from exc
    count = expanded.sum()
    if int(count.detach().item()) == 0:
        raise ObjectiveError("mask selects no supervised values.")
    return values.masked_select(expanded).mean()


def next_token_cross_entropy(logits, target_ids, *, ignore_index=-100, valid_mask=None):
    """Causal next-token CE for logits [B,S,V] and token IDs [B,S]."""
    logits = _tensor(logits, "logits", floating=True)
    target_ids = _tensor(target_ids, "target_ids", floating=False)
    if logits.ndim != 3 or target_ids.ndim != 2 or logits.shape[:2] != target_ids.shape:
        raise ObjectiveError("next-token tensors must have shapes [B,S,V] and [B,S].")
    if logits.size(1) < 2:
        raise ObjectiveError("next-token loss requires sequence length >= 2.")
    labels = target_ids[:, 1:].long()
    losses = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)),
        labels.reshape(-1), reduction="none", ignore_index=ignore_index).reshape_as(labels)
    mask = labels.ne(ignore_index)
    if valid_mask is not None:
        if valid_mask.shape != target_ids.shape:
            raise ObjectiveError("valid_mask must match target_ids [B,S].")
        mask = mask & valid_mask[:, 1:].to(device=mask.device, dtype=torch.bool)
    return _masked_mean(losses, mask)


def biological_sequence_cross_entropy(logits, target_ids, *, ignore_index=-100, valid_mask=None):
    """Categorical sequence CE for biological alphabet logits [B,S,V]."""
    logits = _tensor(logits, "logits", floating=True)
    target_ids = _tensor(target_ids, "target_ids", floating=False)
    if logits.ndim != 3 or target_ids.shape != logits.shape[:2]:
        raise ObjectiveError("biological logits/targets must have shapes [B,S,V] and [B,S].")
    losses = F.cross_entropy(logits.transpose(1, 2), target_ids.long(),
        reduction="none", ignore_index=ignore_index)
    mask = target_ids.ne(ignore_index)
    if valid_mask is not None:
        if valid_mask.shape != target_ids.shape:
            raise ObjectiveError("valid_mask must match biological target shape [B,S].")
        mask = mask & valid_mask.to(device=mask.device, dtype=torch.bool)
    return _masked_mean(losses, mask)


def feature_reconstruction_loss(prediction, target, *, mask=None, loss="mse"):
    """Elementwise MSE or L1 reconstruction with optional broadcastable mask."""
    prediction = _tensor(prediction, "prediction", floating=True)
    target = _tensor(target, "target", floating=True)
    if prediction.shape != target.shape:
        raise ObjectiveError("Reconstruction prediction and target shapes must match exactly.")
    if loss == "mse":
        values = (prediction - target).square()
    elif loss == "l1":
        values = (prediction - target).abs()
    else:
        raise ObjectiveError("loss must be 'mse' or 'l1'.")
    return _masked_mean(values, mask)


def video_temporal_order_cross_entropy(logits, target_order):
    """Classify a supplied temporal permutation/order label."""
    logits = _tensor(logits, "logits", floating=True)
    target_order = _tensor(target_order, "target_order", floating=False)
    if logits.ndim != 2 or target_order.ndim != 1 or logits.size(0) != target_order.size(0):
        raise ObjectiveError("video order tensors must have shapes [B,C] and [B].")
    return F.cross_entropy(logits, target_order.long())


def graph_structure_loss(node_prediction, node_target, *, edge_logits=None, edge_targets=None,
                         node_mask=None, edge_mask=None, node_weight=1.0, edge_weight=1.0):
    """Node-feature regression plus optional sampled-candidate edge BCE."""
    if not math.isfinite(node_weight) or node_weight < 0:
        raise ObjectiveError("node_weight must be finite and non-negative.")
    if not math.isfinite(edge_weight) or edge_weight < 0:
        raise ObjectiveError("edge_weight must be finite and non-negative.")
    node_loss = feature_reconstruction_loss(node_prediction, node_target, mask=node_mask)
    total = node_loss * node_weight
    metrics = {"node_loss": float(node_loss.detach().item())}
    if (edge_logits is None) != (edge_targets is None):
        raise ObjectiveError("edge_logits and edge_targets must be supplied together.")
    if edge_logits is not None:
        edge_logits = _tensor(edge_logits, "edge_logits", floating=True)
        edge_targets = _tensor(edge_targets, "edge_targets", floating=True)
        if edge_logits.shape != edge_targets.shape:
            raise ObjectiveError("Edge logits and targets must have identical shapes.")
        edge_values = F.binary_cross_entropy_with_logits(edge_logits, edge_targets, reduction="none")
        edge_loss = _masked_mean(edge_values, edge_mask)
        total = total + edge_loss * edge_weight
        metrics["edge_loss"] = float(edge_loss.detach().item())
    if node_weight == 0 and (edge_logits is None or edge_weight == 0):
        raise ObjectiveError("At least one graph loss weight must be positive.")
    return total, metrics


def point_cloud_chamfer_loss(prediction, target, *, max_points=2048, chunk_size=256):
    """Symmetric squared Chamfer distance for bounded XYZ point sets [B,N,3]."""
    prediction = _tensor(prediction, "prediction", floating=True)
    target = _tensor(target, "target", floating=True)
    if prediction.ndim != 3 or target.ndim != 3 or prediction.size(0) != target.size(0):
        raise ObjectiveError("Point clouds must have shapes [B,N,3] with matching batches.")
    if prediction.size(-1) != 3 or target.size(-1) != 3:
        raise ObjectiveError("Chamfer distance expects XYZ coordinates (last dimension 3).")
    if prediction.size(1) < 1 or target.size(1) < 1:
        raise ObjectiveError("Point clouds cannot be empty.")
    if max_points < 1 or chunk_size < 1:
        raise ObjectiveError("max_points and chunk_size must be positive.")
    if prediction.size(1) > max_points or target.size(1) > max_points:
        raise ObjectiveError(f"Point sets exceed the configured {max_points}-point safety bound.")
    forward_parts = []
    for start in range(0, prediction.size(1), chunk_size):
        distances = torch.cdist(prediction[:, start:start + chunk_size], target, p=2).square()
        forward_parts.append(distances.amin(dim=-1))
    backward_parts = []
    for start in range(0, target.size(1), chunk_size):
        distances = torch.cdist(target[:, start:start + chunk_size], prediction, p=2).square()
        backward_parts.append(distances.amin(dim=-1))
    return (torch.cat(forward_parts, dim=1).mean(dim=1) +
            torch.cat(backward_parts, dim=1).mean(dim=1)).mean()


def latent_prediction_loss(prediction, target):
    """MSE representation prediction; target branch is stop-gradient."""
    prediction = _tensor(prediction, "prediction", floating=True)
    target = _tensor(target, "target", floating=True)
    if prediction.shape != target.shape:
        raise ObjectiveError("Latent prediction and target shapes must match.")
    return F.mse_loss(prediction, target.detach())


def _payload(batch):
    payload = getattr(batch, "payload", None)
    if not isinstance(payload, Mapping):
        raise ObjectiveError("ObjectiveBatch.payload must be a mapping of explicit tensors.")
    if payload.get("_aurora_binary_omitted") or payload.get("media_payload_status") == "metadata_only":
        raise ObjectiveError("Metadata-only media references cannot be used as tensor supervision.")
    return payload


def register_default_objectives(scheduler):
    """Register supported losses; this never approves batches or data sources."""
    def register(family, task, fn):
        def run(batch):
            return fn(_payload(batch))
        scheduler.register(family, task, run)

    for family in ("text", "code", "documents", "symbolic"):
        register(family, "next_token", lambda p: next_token_cross_entropy(
            p["logits"], p["target_ids"], valid_mask=p.get("valid_mask")))
    register("biological_sequences", "categorical", lambda p: biological_sequence_cross_entropy(
        p["logits"], p["target_ids"], ignore_index=p.get("ignore_index", -100),
        valid_mask=p.get("valid_mask")))
    for family in ("images", "audio", "speech", "music", "structured", "sensor_timeseries", "geospatial"):
        register(family, "reconstruction", lambda p: feature_reconstruction_loss(
            p["prediction"], p["target"], mask=p.get("mask"), loss=p.get("loss", "mse")))
    register("video", "temporal_order", lambda p: video_temporal_order_cross_entropy(
        p["logits"], p["target_order"]))
    register("graphs_knowledge", "structure", lambda p: graph_structure_loss(
        p["node_prediction"], p["node_target"], edge_logits=p.get("edge_logits"),
        edge_targets=p.get("edge_targets"), node_mask=p.get("node_mask"),
        edge_mask=p.get("edge_mask"), node_weight=p.get("node_weight", 1.0),
        edge_weight=p.get("edge_weight", 1.0)))
    register("3d_geometry", "chamfer", lambda p: point_cloud_chamfer_loss(
        p["prediction"], p["target"], max_points=p.get("max_points", 2048),
        chunk_size=p.get("chunk_size", 256)))
    register("cross_modal", "alignment", lambda p: symmetric_cross_modal_alignment_loss(
        p["left"], p["right"], temperature=p.get("temperature", 0.07)))
    register("latent", "prediction", lambda p: latent_prediction_loss(p["prediction"], p["target"]))

    # Complete objective-family coverage for the 21-lane capability map.
    # These aliases reuse task-shaped losses; they do not claim native model
    # heads/codecs exist. A caller must supply correctly typed predictions
    # and targets from a reviewed modality adapter.
    for family in ("chemistry", "physics", "haptics", "robotics_actions",
                   "spatial_motion", "tables", "realtime_streaming"):
        register(family, "reconstruction", lambda p: feature_reconstruction_loss(
            p["prediction"], p["target"], mask=p.get("mask"), loss=p.get("loss", "mse")))
    for family in ("long_context",):
        register(family, "next_token", lambda p: next_token_cross_entropy(
            p["logits"], p["target_ids"], valid_mask=p.get("valid_mask")))
    return tuple(sorted(scheduler.registered_objectives))
