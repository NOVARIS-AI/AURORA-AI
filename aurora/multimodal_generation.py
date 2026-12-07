"""Open-world modality-specific output pathways for AURORA's shared foundation.

The registry is architectural infrastructure, not evidence that a modality has
been trained. Concrete generators must decode to native outputs and provide
modality-specific validators and held-out evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

import torch
from torch import nn


class GenerationError(ValueError):
    """Raised when a generation request or modality output violates its contract."""


@dataclass(frozen=True)
class GenerationRequest:
    """Request an output in a named modality from shared hidden states."""

    modality: str
    hidden_states: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)
    constraints: dict[str, Any] = field(default_factory=dict)

    def validate(self, *, expected_hidden_size: int | None = None) -> None:
        if not isinstance(self.modality, str) or not self.modality.strip():
            raise GenerationError("modality must be a non-empty open-world identifier.")
        if not isinstance(self.hidden_states, torch.Tensor) or self.hidden_states.ndim != 3:
            raise GenerationError("hidden_states must have shape [batch, sequence, hidden].")
        batch, sequence, hidden = self.hidden_states.shape
        if min(batch, sequence, hidden) < 1:
            raise GenerationError("hidden_states dimensions must be non-zero.")
        if not self.hidden_states.is_floating_point() or not torch.isfinite(self.hidden_states).all():
            raise GenerationError("hidden_states must be finite floating-point values.")
        if expected_hidden_size is not None and hidden != expected_hidden_size:
            raise GenerationError(
                f"Expected hidden size {expected_hidden_size}, received {hidden}."
            )
        if not isinstance(self.metadata, dict) or not isinstance(self.constraints, dict):
            raise GenerationError("metadata and constraints must be dictionaries.")


@dataclass
class GeneratedModality:
    """Native or typed output plus the metadata needed to interpret and validate it."""

    modality: str
    payload: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, *, expected_modality: str | None = None) -> None:
        if not isinstance(self.modality, str) or not self.modality.strip():
            raise GenerationError("Generated output must declare a modality.")
        if expected_modality is not None and self.modality != expected_modality:
            raise GenerationError("Generator returned an output for a different modality.")
        if self.payload is None:
            raise GenerationError("Generated payload cannot be None.")
        if not isinstance(self.metadata, dict):
            raise GenerationError("Generated output metadata must be a dictionary.")


@runtime_checkable
class ModalityGenerator(Protocol):
    """A modality-specific decoder, synthesizer, predictor or serializer."""

    modality: str

    def generate(self, request: GenerationRequest) -> GeneratedModality:
        """Produce a typed output in the generator's declared modality."""
        ...


OutputValidator = Callable[[GeneratedModality, GenerationRequest], None]


class ModalityGeneratorRegistry:
    """Open-world registry of modality-specific output pathways."""

    def __init__(self) -> None:
        self._generators: dict[str, ModalityGenerator] = {}
        self._validators: dict[str, OutputValidator] = {}

    def register(
        self,
        generator: ModalityGenerator,
        *,
        validator: OutputValidator | None = None,
        replace: bool = False,
    ) -> None:
        modality = getattr(generator, "modality", None)
        if not isinstance(modality, str) or not modality.strip():
            raise GenerationError("Generator must declare a non-empty modality identifier.")
        if not callable(getattr(generator, "generate", None)):
            raise GenerationError("Generator must implement generate().")
        if modality in self._generators and not replace:
            raise GenerationError(f"A generator is already registered for {modality}.")
        if validator is not None and not callable(validator):
            raise GenerationError("validator must be callable.")
        self._generators[modality] = generator
        if validator is None:
            self._validators.pop(modality, None)
        else:
            self._validators[modality] = validator

    def get(self, modality: str) -> ModalityGenerator:
        try:
            return self._generators[modality]
        except KeyError as exc:
            raise GenerationError(f"No generator registered for modality: {modality}") from exc

    def generate(self, request: GenerationRequest) -> GeneratedModality:
        request.validate()
        generator = self.get(request.modality)
        result = generator.generate(request)
        if not isinstance(result, GeneratedModality):
            raise GenerationError("Generator must return GeneratedModality.")
        result.validate(expected_modality=request.modality)
        validator = self._validators.get(request.modality)
        if validator is not None:
            validator(result, request)
        return result

    @property
    def registered_modalities(self) -> tuple[str, ...]:
        return tuple(sorted(self._generators))


class TextNextTokenGenerator:
    """Initial text/code token-prediction head backed by a model output projection.

    This deliberately predicts the next token only. It is not an autoregressive
    text decoder, tokenizer, or evidence of trained language generation.
    """

    def __init__(self, output_head: nn.Module, *, modality: str = "text_and_code") -> None:
        if not isinstance(modality, str) or not modality.strip():
            raise GenerationError("Text generator modality must be a non-empty identifier.")
        if not callable(output_head):
            raise GenerationError("output_head must be a callable projection module.")
        self.output_head = output_head
        self.modality = modality

    def generate(self, request: GenerationRequest) -> GeneratedModality:
        if request.modality != self.modality:
            raise GenerationError("Text token predictor received a different target modality.")
        hidden = request.hidden_states[:, -1, :]
        logits = self.output_head(hidden)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
            raise GenerationError("Text output head must return [batch, vocabulary] logits.")
        if not torch.isfinite(logits).all():
            raise GenerationError("Text output logits must be finite.")
        token_ids = logits.argmax(dim=-1, keepdim=True)
        return GeneratedModality(
            modality=self.modality,
            payload={"token_ids": token_ids, "logits": logits},
            metadata={
                "operation": "next_token_prediction",
                "autoregressive": False,
                "tokenizer": request.metadata.get("tokenizer", "unspecified"),
            },
        )
