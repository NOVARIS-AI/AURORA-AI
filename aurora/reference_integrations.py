"""Optional, isolated entry points for selected upstream research models.

These adapters let AURORA benchmark or study upstream components without making
third-party runtimes part of the core model or claiming their weights as AURORA.
"""
from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from aurora.multimodal_adapters import EncodedModality, ModalityAdapterError, ModalityInput


def load_qwen3_omni(
    checkpoint: str,
    *,
    model_kwargs: Mapping[str, Any] | None = None,
    processor_kwargs: Mapping[str, Any] | None = None,
) -> tuple[nn.Module, Any]:
    """Load the official Qwen3-Omni Transformers implementation on demand.

    Requires a compatible Transformers release (the upstream README recommends
    Transformers >=5.2.0) and a separately reviewed checkpoint. This function
    downloads nothing unless the caller invokes it.
    """
    try:
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
    except ImportError as exc:
        raise ImportError(
            "Qwen3-Omni integration requires a compatible Transformers install. "
            'Install AURORA with the "references" extra first.'
        ) from exc

    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        checkpoint, **dict(model_kwargs or {})
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(
        checkpoint, **dict(processor_kwargs or {})
    )
    return model, processor


class VJEPA2VideoAdapter(nn.Module):
    """Adapt the official Hugging Face V-JEPA 2 encoder to AURORA's token contract.

    The payload is a mapping with a frames key (one decoded video as a list of
    frames) and optional timestamps_seconds. An optional projection maps the
    upstream feature width into AURORA's shared hidden width. Keep this module
    registered in the owning model/optimizer if the projection is trainable.
    The upstream encoder is frozen by default for safe evaluation.
    """

    modality = "video"

    def __init__(
        self,
        checkpoint: str,
        *,
        projection: nn.Module | None = None,
        freeze_encoder: bool = True,
        model_kwargs: Mapping[str, Any] | None = None,
        processor_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoVideoProcessor
        except ImportError as exc:
            raise ImportError(
                'V-JEPA 2 integration requires the AURORA "references" extra.'
            ) from exc

        self.processor = AutoVideoProcessor.from_pretrained(
            checkpoint, **dict(processor_kwargs or {})
        )
        self.encoder = AutoModel.from_pretrained(checkpoint, **dict(model_kwargs or {}))
        self.projection = projection if projection is not None else nn.Identity()
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, item: ModalityInput, *, hidden_size: int) -> EncodedModality:
        if item.modality != self.modality:
            raise ModalityAdapterError(
                f"V-JEPA 2 adapter accepts modality 'video', got {item.modality!r}."
            )
        if not isinstance(item.payload, Mapping) or "frames" not in item.payload:
            raise ModalityAdapterError(
                "V-JEPA 2 payload must be a mapping containing decoded frames."
            )
        frames = item.payload["frames"]
        if not isinstance(frames, (list, tuple)) or not frames:
            raise ModalityAdapterError("frames must be a non-empty sequence of frames.")

        device = next(self.encoder.parameters()).device
        encoded_inputs = self.processor(videos=[list(frames)], return_tensors="pt")
        encoded_inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded_inputs.items()
        }
        if self.freeze_encoder:
            with torch.no_grad():
                output = self.encoder(**encoded_inputs)
        else:
            output = self.encoder(**encoded_inputs)

        tokens = getattr(output, "last_hidden_state", None)
        if tokens is None and isinstance(output, (tuple, list)) and output:
            tokens = output[0]
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3:
            raise ModalityAdapterError(
                "V-JEPA 2 encoder must return token features shaped [batch, sequence, hidden]."
            )
        tokens = self.projection(tokens)
        if tokens.shape[-1] != hidden_size:
            raise ModalityAdapterError(
                f"V-JEPA 2 features have width {tokens.shape[-1]}, but AURORA expects "
                f"{hidden_size}; supply a projection module with that output width."
            )

        source_timestamps = item.payload.get("timestamps_seconds")
        timestamps = None
        segment_metadata = {
            "upstream": "facebookresearch/vjepa2",
            "checkpoint": item.metadata.get("checkpoint", "caller-supplied"),
            "encoder_frozen": self.freeze_encoder,
        }
        if source_timestamps is not None:
            source_timestamps = torch.as_tensor(
                source_timestamps, dtype=torch.float32, device=device
            )
            if source_timestamps.ndim != 1 or not torch.isfinite(source_timestamps).all():
                raise ModalityAdapterError(
                    "source frame timestamps must be a finite one-dimensional sequence."
                )
            if torch.any(source_timestamps < 0):
                raise ModalityAdapterError("source frame timestamps must be non-negative.")
            if source_timestamps.numel() == tokens.shape[1]:
                timestamps = source_timestamps
            else:
                # Frame times are not token times: preserve them without inventing
                # a frame-to-patch alignment that the upstream processor did not expose.
                segment_metadata["source_frame_timestamps_seconds"] = source_timestamps
        attention_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        result = EncodedModality(
            modality=self.modality,
            embeddings=tokens,
            attention_mask=attention_mask,
            timestamps_seconds=timestamps,
            segment_metadata=segment_metadata,
        )
        result.validate(expected_hidden_size=hidden_size)
        return result
