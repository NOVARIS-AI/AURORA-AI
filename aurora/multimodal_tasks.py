"""Task-aware loss routing from decoded modality tensors into AURORA."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from aurora.multimodal_objectives import (
    biological_sequence_loss,
    feature_reconstruction_loss,
    graph_link_prediction_loss,
    point_cloud_chamfer_loss,
    next_token_loss,
    temporal_order_loss,
)
from aurora.multimodal_system import AuroraMultimodalSystem


class MultimodalTaskError(ValueError):
    """Raised when a batch does not satisfy its modality task contract."""


def make_patch_mask(
    batch_size: int,
    patch_count: int,
    *,
    mask_ratio: float = 0.4,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create a reproducible per-image mask, keeping at least one visible patch."""
    if batch_size < 1 or patch_count < 2 or not 0.0 < mask_ratio < 1.0:
        raise ValueError("Need a non-empty batch, at least two patches, and mask_ratio in (0,1).")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    count = min(patch_count - 1, max(1, round(patch_count * mask_ratio)))
    scores = torch.rand(batch_size, patch_count, generator=generator)
    selected = scores.argsort(dim=1)[:, :count]
    mask = torch.zeros(batch_size, patch_count, dtype=torch.bool)
    mask.scatter_(1, selected, True)
    return mask.to(device)



def make_video_order_variants(frames: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    """Create four labelled temporal permutations from one decoded clip."""
    if frames.ndim != 5 or frames.size(0) != 1 or frames.size(1) < 4:
        raise ValueError("video frames must be [1,T,3,H,W] with T>=4.")
    count = frames.size(1)
    orders = [
        list(range(count)),
        list(reversed(range(count))),
        list(range(0, count, 2)) + list(range(1, count, 2)),
        list(range(1, count, 2)) + list(range(0, count, 2)),
    ]
    variants = []
    for label, order in enumerate(orders):
        indices = torch.tensor(order, dtype=torch.long, device=frames.device)
        variants.append({
            "frames": frames.index_select(1, indices),
            "order_labels": torch.tensor([label], dtype=torch.long, device=frames.device),
        })
    return variants


def _patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    if images.ndim != 4 or images.size(1) != 3:
        raise MultimodalTaskError("Image targets must have shape [B,3,H,W].")
    batch, channels, height, width = images.shape
    if height % patch_size or width % patch_size:
        raise MultimodalTaskError("Image dimensions must be divisible by the configured patch size.")
    patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    return patches.permute(0, 2, 3, 1, 4, 5).reshape(
        batch, -1, channels, patch_size, patch_size
    )


def _negative_edges(edge_index: torch.Tensor, node_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    if edge_index.ndim != 3 or edge_index.size(-1) != 2 or edge_index.dtype != torch.long:
        raise MultimodalTaskError("edge_index must be [B,E,2] long.")
    batch_size, edge_count, _ = edge_index.shape
    if edge_count < 1:
        raise MultimodalTaskError("Graph batches need at least one positive edge.")
    candidates = []
    labels = []
    for batch in range(batch_size):
        positives = [tuple(map(int, edge)) for edge in edge_index[batch].tolist()]
        known = set(positives)
        negatives = [
            (left, right)
            for left in range(node_count)
            for right in range(node_count)
            if left != right and (left, right) not in known
        ]
        if len(negatives) < edge_count:
            raise MultimodalTaskError("Graph has too few absent candidate edges for balanced link prediction.")
        selected = negatives[:edge_count]
        candidates.append(positives + selected)
        labels.append([1.0] * edge_count + [0.0] * edge_count)
    return (
        torch.tensor(candidates, dtype=torch.long, device=edge_index.device),
        torch.tensor(labels, dtype=torch.float32, device=edge_index.device),
    )


def compute_modality_loss(
    model: AuroraMultimodalSystem,
    batch: dict[str, object],
) -> torch.Tensor:
    """Compute a causal, reconstruction, temporal, or graph objective for one batch."""
    if not isinstance(batch, dict) or not isinstance(batch.get("modality"), str):
        raise MultimodalTaskError("Each batch must contain a modality name and an inputs mapping.")
    modality = batch["modality"]
    inputs = batch.get("inputs")
    if not isinstance(inputs, dict):
        raise MultimodalTaskError("Batch inputs must be a tensor mapping.")

    if modality == "biological_sequences":
        tokens = inputs.get("token_ids")
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.size(1) < 2:
            raise MultimodalTaskError("Biological sequence batches need token_ids [B,S] with S>=2.")
        output = model(modality, {"token_ids": tokens[:, :-1]})
        return biological_sequence_loss(
            output["logits"], tokens[:, 1:],
            ignore_index=int(inputs.get("ignore_index", -100)),
            token_mask=inputs.get("token_mask"),
        )

    if modality in model.SYMBOLIC or modality == "text" or (modality == "music" and "token_ids" in inputs):
        tokens = inputs.get("token_ids")
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.size(1) < 2:
            raise MultimodalTaskError("Symbolic next-token batches need token_ids [B,S] with S>=2.")
        model_inputs = {"token_ids": tokens[:, :-1]}
        output = model(modality, model_inputs)
        return next_token_loss(output["logits"], tokens[:, 1:])

    if modality == "images":
        pixels = inputs.get("pixels")
        patch_mask = inputs.get("patch_mask")
        if not isinstance(pixels, torch.Tensor) or not isinstance(patch_mask, torch.Tensor):
            raise MultimodalTaskError("Image batches need pixels and a boolean patch_mask.")
        if patch_mask.dtype != torch.bool or patch_mask.ndim != 2:
            raise MultimodalTaskError("patch_mask must be boolean [B,patch_count].")
        if patch_mask.all(dim=1).any():
            raise MultimodalTaskError("Each image must retain at least one visible patch.")
        output = model(modality, {"pixels": pixels, "patch_mask": patch_mask})
        targets = _patchify(pixels, model.vision_encoder.patch_size)
        mask = patch_mask[:, :, None, None, None]
        return feature_reconstruction_loss(output["reconstruction"], targets, mask=mask)

    if modality in model.AUDIO:
        waveform = inputs.get("waveform")
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
            raise MultimodalTaskError("Audio batches need waveform [B,C,T].")
        hop = model.audio_encoder.hop_size
        if waveform.size(-1) < 2 * hop or waveform.size(-1) % hop:
            raise MultimodalTaskError("Audio duration must contain at least two complete encoder hops.")
        output = model(modality, {"waveform": waveform[:, :, :-hop]})
        target = waveform[:, :, hop:].reshape(
            waveform.size(0), waveform.size(1), -1, hop
        ).permute(0, 2, 1, 3)
        return feature_reconstruction_loss(output["reconstruction"], target)

    if modality in model.STRUCTURED:
        values = inputs.get("values")
        if not isinstance(values, torch.Tensor) or values.ndim != 3 or values.size(1) < 2:
            raise MultimodalTaskError("Structured batches need values [B,S,F] with S>=2.")
        output = model(modality, {"values": values[:, :-1]})
        return feature_reconstruction_loss(output["reconstruction"], values[:, 1:])

    if modality == "3d_geometry":
        coordinates = inputs.get("coordinates")
        kind_ids = inputs.get("kind_ids")
        if not isinstance(coordinates, torch.Tensor) or coordinates.ndim != 3 or coordinates.size(-1) != 3:
            raise MultimodalTaskError("3D geometry batches need coordinates [B,N,3].")
        if not isinstance(kind_ids, torch.Tensor) or kind_ids.shape != coordinates.shape[:2]:
            raise MultimodalTaskError("3D geometry batches need aligned kind_ids [B,N].")
        output = model(modality, {"coordinates": coordinates, "kind_ids": kind_ids})
        return point_cloud_chamfer_loss(output["point_cloud"]["points"], coordinates)

    if modality in model.SPATIAL:
        coordinates = inputs.get("coordinates")
        kind_ids = inputs.get("kind_ids")
        if not isinstance(coordinates, torch.Tensor) or not isinstance(kind_ids, torch.Tensor):
            raise MultimodalTaskError("Spatial batches need coordinates and kind_ids.")
        if coordinates.size(1) < 2 or kind_ids.size(1) < 2:
            raise MultimodalTaskError("Spatial next-step batches need at least two time steps.")
        output = model(modality, {
            "coordinates": coordinates[:, :-1],
            "kind_ids": kind_ids[:, :-1],
        })
        return feature_reconstruction_loss(output["reconstruction"], coordinates[:, 1:])

    if modality == "video":
        frames = inputs.get("frames")
        labels = inputs.get("order_labels")
        if not isinstance(frames, torch.Tensor) or not isinstance(labels, torch.Tensor):
            raise MultimodalTaskError("Video batches need sampled frames and order_labels.")
        output = model(modality, {"frames": frames})
        return temporal_order_loss(output["temporal_order_logits"], labels)

    if modality == "graphs_knowledge":
        node_features = inputs.get("node_features")
        edge_index = inputs.get("edge_index")
        if not isinstance(node_features, torch.Tensor) or not isinstance(edge_index, torch.Tensor):
            raise MultimodalTaskError("Graph batches need node_features and positive edge_index.")
        candidate_edges, labels = _negative_edges(edge_index, node_features.size(1))
        model_inputs = {"node_features": node_features, "edge_index": candidate_edges}
        if isinstance(inputs.get("adjacency_mask"), torch.Tensor):
            model_inputs["adjacency_mask"] = inputs["adjacency_mask"]
        output = model(modality, model_inputs)
        edge_loss = graph_link_prediction_loss(output["edge_logits"], labels)
        node_loss = feature_reconstruction_loss(output["node_feature_predictions"], node_features)
        return edge_loss + node_loss

    raise MultimodalTaskError(f"No training objective is registered for modality {modality!r}.")
