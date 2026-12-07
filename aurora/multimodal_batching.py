"""Homogeneous, provenance-preserving batches for verified multimodal artifacts.

This layer groups only matching modality and split records. It does not confer
training approval and deliberately does not construct ObjectiveBatch objects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import torch

from aurora.multimodal_artifact_loader import (
    DecodedArtifact,
    ModalityArtifactDecoderRegistry,
)
from aurora.multimodal_dataset import VerifiedSample


class MultimodalBatchError(ValueError):
    """A group cannot be collated without losing tensor or provenance meaning."""


@dataclass(frozen=True)
class VerifiedModalityBatch:
    modality: str
    capability_lane: str
    split: str
    tensors: Mapping[str, torch.Tensor]
    sample_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    content_sha256: tuple[str, ...]
    metadata: tuple[Mapping[str, object], ...]
    valid_masks: Mapping[str, torch.Tensor]


# These axes represent sequence/time, not arbitrary image or feature dimensions.
_SEQUENCE_AXES = {
    "token_ids": 1,
    "waveform": 2,
    "values": 1,
    "coordinates": 1,
    "kind_ids": 1,
    "node_features": 1,
    "frames": 1,
}


def _collate_tensor(name: str, values: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
    if any(value.device != values[0].device or value.dtype != values[0].dtype for value in values):
        raise MultimodalBatchError(f"{name} tensors must share device and dtype.")
    if all(value.shape == values[0].shape for value in values):
        return torch.cat(values, dim=0), None

    axis = _SEQUENCE_AXES.get(name)
    if axis is None or any(value.ndim != values[0].ndim for value in values):
        raise MultimodalBatchError(f"{name} has incompatible shapes; no safe padding axis is defined.")
    reference = list(values[0].shape)
    if any(any(size != reference[i] for i, size in enumerate(value.shape) if i != axis)
           for value in values):
        raise MultimodalBatchError(f"{name} differs outside its declared sequence axis.")
    maximum = max(value.shape[axis] for value in values)
    padded = []
    mask = torch.zeros((len(values), maximum), dtype=torch.bool, device=values[0].device)
    for index, value in enumerate(values):
        length = value.shape[axis]
        pad_shape = list(value.shape)
        pad_shape[axis] = maximum - length
        if pad_shape[axis]:
            padding = torch.zeros(pad_shape, dtype=value.dtype, device=value.device)
            value = torch.cat((value, padding), dim=axis)
        padded.append(value)
        mask[index, :length] = True
    return torch.cat(padded, dim=0), mask


def collate_decoded_artifacts(
    artifacts: Iterable[DecodedArtifact],
) -> tuple[VerifiedModalityBatch, ...]:
    """Collate decoded samples by (modality, split), preserving every source receipt.

    Variable sequence lengths are zero-padded only along explicitly declared
    sequence axes, with boolean validity masks. Images and other fixed-shape
    tensors must match exactly. Mixed modalities/splits never share a batch.
    """
    groups: dict[tuple[str, str], list[DecodedArtifact]] = {}
    for artifact in artifacts:
        if not isinstance(artifact, DecodedArtifact):
            raise MultimodalBatchError("Only DecodedArtifact records can be collated.")
        groups.setdefault((artifact.modality, artifact.split), []).append(artifact)
    if not groups:
        raise MultimodalBatchError("At least one decoded artifact is required.")

    batches = []
    for (modality, split), items in sorted(groups.items()):
        lane = items[0].capability_lane
        if any(item.capability_lane != lane for item in items):
            raise MultimodalBatchError("A modality group cannot mix capability lanes.")
        names = set(items[0].tensors)
        if any(set(item.tensors) != names for item in items):
            raise MultimodalBatchError("Samples in a group must expose identical tensor fields.")
        tensors: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        for name in sorted(names):
            combined, mask = _collate_tensor(name, [item.tensors[name] for item in items])
            tensors[name] = combined
            if mask is not None:
                masks[name] = mask
        batches.append(VerifiedModalityBatch(
            modality=modality,
            capability_lane=lane,
            split=split,
            tensors=tensors,
            sample_ids=tuple(item.sample_id for item in items),
            source_ids=tuple(item.source_id for item in items),
            content_sha256=tuple(item.content_sha256 for item in items),
            metadata=tuple(dict(item.metadata) for item in items),
            valid_masks=masks,
        ))
    return tuple(batches)


def decode_and_collate_verified_samples(
    samples: Iterable[VerifiedSample],
    *,
    decoder_registry: ModalityArtifactDecoderRegistry | None = None,
) -> tuple[VerifiedModalityBatch, ...]:
    """Re-verify hashes through the decoder, then produce homogeneous batches."""
    decoder = decoder_registry or ModalityArtifactDecoderRegistry()
    decoded = [decoder.decode(sample) for sample in samples]
    return collate_decoded_artifacts(decoded)
