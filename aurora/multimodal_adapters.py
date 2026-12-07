"""Extensible adapter interface for routing typed modalities toward a shared backbone.

No production modality adapters are registered here. This is an architecture seam:
real adapters must be implemented and evaluated independently before training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch


class ModalityAdapterError(ValueError):
    """Raised when a modality adapter or encoded sequence violates its contract."""


@dataclass(frozen=True)
class ModalityInput:
    modality: str
    payload: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.modality, str) or not self.modality.strip():
            raise ModalityAdapterError("modality must be a non-empty open-world identifier.")
        if not isinstance(self.metadata, dict):
            raise ModalityAdapterError("metadata must be a dictionary.")


@dataclass
class EncodedModality:
    """A modality-specific sequence projected into the shared hidden dimension."""

    modality: str
    embeddings: torch.Tensor
    attention_mask: torch.Tensor
    timestamps_seconds: torch.Tensor | None = None
    segment_metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, *, expected_hidden_size: int | None = None) -> None:
        if not isinstance(self.modality, str) or not self.modality.strip():
            raise ModalityAdapterError("Encoded modality identifier is required.")
        if not isinstance(self.embeddings, torch.Tensor) or self.embeddings.ndim != 3:
            raise ModalityAdapterError("embeddings must have shape [batch, sequence, hidden].")
        batch, sequence, hidden = self.embeddings.shape
        if min(batch, sequence, hidden) < 1:
            raise ModalityAdapterError("Encoded modality dimensions must be non-zero.")
        if not self.embeddings.is_floating_point() or not torch.isfinite(self.embeddings).all():
            raise ModalityAdapterError("embeddings must be finite floating-point values.")
        if expected_hidden_size is not None and hidden != expected_hidden_size:
            raise ModalityAdapterError(
                f"Expected hidden size {expected_hidden_size}, received {hidden}."
            )
        if not isinstance(self.attention_mask, torch.Tensor):
            raise ModalityAdapterError("attention_mask must be a tensor.")
        if tuple(self.attention_mask.shape) != (batch, sequence):
            raise ModalityAdapterError("attention_mask must match [batch, sequence].")
        if self.attention_mask.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64):
            raise ModalityAdapterError("attention_mask must use a boolean or integer dtype.")
        if not torch.all((self.attention_mask == 0) | (self.attention_mask == 1)):
            raise ModalityAdapterError("attention_mask values must be binary.")
        if self.timestamps_seconds is not None:
            if not isinstance(self.timestamps_seconds, torch.Tensor):
                raise ModalityAdapterError("timestamps_seconds must be a tensor.")
            if tuple(self.timestamps_seconds.shape) not in {
                (sequence,), (batch, sequence)
            }:
                raise ModalityAdapterError("timestamps_seconds must have shape [sequence] or [batch, sequence].")
            if not self.timestamps_seconds.is_floating_point():
                raise ModalityAdapterError("timestamps_seconds must be floating-point.")
            if not torch.isfinite(self.timestamps_seconds).all() or torch.any(self.timestamps_seconds < 0):
                raise ModalityAdapterError("timestamps_seconds must be finite and non-negative.")
        if not isinstance(self.segment_metadata, dict):
            raise ModalityAdapterError("segment_metadata must be a dictionary.")


@runtime_checkable
class ModalityAdapter(Protocol):
    """Implementations convert one raw modality into shared-dimension embeddings."""

    modality: str

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        """Encode an input; must preserve timing/units/coordinate metadata as appropriate."""
        ...


class ModalityAdapterRegistry:
    """Explicit registry; accepts new modality names without editing a global enum."""

    def __init__(self) -> None:
        self._adapters: dict[str, ModalityAdapter] = {}

    def register(self, adapter: ModalityAdapter, *, replace: bool = False) -> None:
        modality = getattr(adapter, "modality", None)
        if not isinstance(modality, str) or not modality.strip():
            raise ModalityAdapterError("Adapter must declare a non-empty modality identifier.")
        if not callable(getattr(adapter, "encode", None)):
            raise ModalityAdapterError("Adapter must implement encode().")
        if modality in self._adapters and not replace:
            raise ModalityAdapterError(f"An adapter is already registered for {modality}.")
        self._adapters[modality] = adapter

    def get(self, modality: str) -> ModalityAdapter:
        try:
            return self._adapters[modality]
        except KeyError as exc:
            raise ModalityAdapterError(f"No adapter registered for modality: {modality}") from exc

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        adapter = self.get(item.modality)
        encoded = adapter.encode(item, hidden_size=hidden_size)
        if not isinstance(encoded, EncodedModality):
            raise ModalityAdapterError("Adapter encode() must return EncodedModality.")
        if encoded.modality != item.modality:
            raise ModalityAdapterError("Adapter returned an encoding for a different modality.")
        encoded.validate(expected_hidden_size=hidden_size)
        return encoded

    @property
    def registered_modalities(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))
