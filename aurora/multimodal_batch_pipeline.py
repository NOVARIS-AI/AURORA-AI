"""Connect approved, decoded modality tensors to AURORA's shared model.

This is the in-memory bridge between the rights-gated materialization pipeline
and UnifiedMultimodalTrainingEngine. It deliberately does not fetch, decode,
normalize, or approve files: callers supply finite tensors and provenance.
"""
from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import torch
from aurora.multimodal_training import ObjectiveBatch


class MultimodalBatchPreparationError(ValueError):
    """Raised when a decoded modality batch cannot form a registered objective."""


_FAMILY_ALIASES = {
    "text": "text", "code": "code", "documents": "documents",
    "mathematics": "symbolic", "tool_traces": "symbolic",
    "biological_sequences": "biological_sequences",
    "images": "images", "audio": "audio", "speech": "speech",
    "music": "music", "video": "video", "tables": "structured",
    "scientific_data": "structured", "sensor_timeseries": "sensor_timeseries",
    "geospatial": "geospatial", "graphs_knowledge": "graphs_knowledge",
    "3d_geometry": "3d_geometry",
}


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MultimodalBatchPreparationError(f"{name} must be a mapping.")
    return value


def _require_tensor(mapping: Mapping[str, Any], key: str, *, floating: bool | None = None) -> torch.Tensor:
    value = mapping.get(key)
    if not isinstance(value, torch.Tensor) or value.numel() == 0:
        raise MultimodalBatchPreparationError(f"{key} must be a non-empty torch.Tensor.")
    if floating is True and not value.is_floating_point():
        raise MultimodalBatchPreparationError(f"{key} must be floating-point.")
    if floating is False and value.is_floating_point():
        raise MultimodalBatchPreparationError(f"{key} must use an integer or boolean dtype.")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise MultimodalBatchPreparationError(f"{key} contains non-finite values.")
    return value


def prepare_shared_model_objective_batch(model: torch.nn.Module, raw_batch: Mapping[str, Any]) -> ObjectiveBatch:
    """Run one modality through AuroraMultimodalSystem and shape its objective.

    Required raw fields: modality, inputs, targets, provenance, training_approved.
    Inputs are already decoded/normalized tensors accepted by model.forward.
    """
    raw = _require_mapping(raw_batch, "raw_batch")
    if not isinstance(model, torch.nn.Module):
        raise MultimodalBatchPreparationError("model must be a torch.nn.Module.")
    modality = raw.get("modality")
    if not isinstance(modality, str) or modality not in _FAMILY_ALIASES:
        raise MultimodalBatchPreparationError(f"Unsupported modality: {modality!r}.")
    inputs = _require_mapping(raw.get("inputs"), "inputs")
    targets = _require_mapping(raw.get("targets"), "targets")
    provenance = _require_mapping(raw.get("provenance"), "provenance")
    approved = raw.get("training_approved")
    if not isinstance(approved, bool):
        raise MultimodalBatchPreparationError("training_approved must be an explicit boolean.")

    try:
        outputs = model(modality, inputs)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise MultimodalBatchPreparationError(
            f"Shared model forward failed for modality {modality!r}: {exc}"
        ) from exc
    if not isinstance(outputs, Mapping):
        raise MultimodalBatchPreparationError("Model forward must return an output mapping.")

    family = _FAMILY_ALIASES[modality]
    if modality in {"text", "code", "documents", "mathematics", "tool_traces"}:
        task = "next_token"
        payload = {"logits": _require_tensor(outputs, "logits", floating=True),
                   "target_ids": _require_tensor(targets, "target_ids", floating=False)}
        if "valid_mask" in targets:
            payload["valid_mask"] = _require_tensor(targets, "valid_mask")
    elif modality == "biological_sequences":
        task = "categorical"
        payload = {"logits": _require_tensor(outputs, "logits", floating=True),
                   "target_ids": _require_tensor(targets, "target_ids", floating=False)}
        if "valid_mask" in targets:
            payload["valid_mask"] = _require_tensor(targets, "valid_mask")
        if "ignore_index" in targets:
            payload["ignore_index"] = targets["ignore_index"]
    elif modality in {"images", "audio", "speech", "music", "tables",
                      "scientific_data", "sensor_timeseries", "geospatial"}:
        task = "reconstruction"
        payload = {"prediction": _require_tensor(outputs, "reconstruction", floating=True),
                   "target": _require_tensor(targets, "target", floating=True)}
        if "mask" in targets:
            payload["mask"] = _require_tensor(targets, "mask")
        if "loss" in targets:
            payload["loss"] = targets["loss"]
    elif modality == "video":
        task = "temporal_order"
        payload = {"logits": _require_tensor(outputs, "temporal_order_logits", floating=True),
                   "target_order": _require_tensor(targets, "target_order", floating=False)}
    elif modality == "graphs_knowledge":
        task = "structure"
        payload = {"node_prediction": _require_tensor(outputs, "node_feature_predictions", floating=True),
                   "node_target": _require_tensor(targets, "node_target", floating=True)}
        if "adjacency_logits" in outputs and "edge_targets" in targets:
            payload["edge_logits"] = _require_tensor(outputs, "adjacency_logits", floating=True)
            payload["edge_targets"] = _require_tensor(targets, "edge_targets", floating=True)
        for key in ("node_mask", "edge_mask"):
            if key in targets:
                payload[key] = _require_tensor(targets, key)
        for key in ("node_weight", "edge_weight"):
            if key in targets:
                payload[key] = targets[key]
    elif modality == "3d_geometry":
        task = "chamfer"
        payload = {"prediction": _require_tensor(outputs, "point_cloud", floating=True),
                   "target": _require_tensor(targets, "target", floating=True)}
        for key in ("max_points", "chunk_size"):
            if key in targets:
                payload[key] = targets[key]
    else:
        raise MultimodalBatchPreparationError(f"No objective mapping for modality {modality!r}.")

    return ObjectiveBatch(family=family, task=task, payload=payload,
                          provenance=dict(provenance), training_approved=approved)
