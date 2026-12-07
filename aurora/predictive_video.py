"""AURORA-native predictive video representation learning experiment.

This is an independently authored, JEPA-inspired research pathway. It does not
contain copied V-JEPA code, imported checkpoints, or pretrained capabilities.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from aurora.multimodal_encoders import VideoFrameEncoder
from aurora.multimodal_adapters import ModalityAdapterError
from aurora.multimodal_objectives import latent_prediction_loss


class PredictiveVideoOutput(NamedTuple):
    predictions: torch.Tensor
    target_latents: torch.Tensor
    loss: torch.Tensor


class CrossAttentionPredictor(nn.Module):
    """Predict a variable-length target token sequence from context tokens."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_heads: int = 4,
        max_target_tokens: int = 4096,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        if min(hidden_size, num_heads, max_target_tokens, mlp_ratio) < 1:
            raise ValueError("Predictor dimensions must be positive.")
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads.")
        self.hidden_size = hidden_size
        self.max_target_tokens = max_target_tokens
        self.query_position = nn.Embedding(max_target_tokens, hidden_size)
        self.query_norm = nn.LayerNorm(hidden_size)
        self.context_norm = nn.LayerNorm(hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True
        )
        self.output_norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * mlp_ratio),
            nn.GELU(),
            nn.Linear(hidden_size * mlp_ratio, hidden_size),
        )

    def forward(
        self,
        context_tokens: torch.Tensor,
        *,
        target_length: int,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if context_tokens.ndim != 3:
            raise ModalityAdapterError("Context tokens must have shape [B,T,D].")
        batch, context_length, hidden = context_tokens.shape
        if min(batch, context_length) < 1 or hidden != self.hidden_size:
            raise ModalityAdapterError("Context token dimensions are invalid.")
        if target_length < 1 or target_length > self.max_target_tokens:
            raise ModalityAdapterError(
                f"Target token count must be in [1, {self.max_target_tokens}]."
            )
        if not context_tokens.is_floating_point() or not torch.isfinite(context_tokens).all():
            raise ModalityAdapterError("Context tokens must be finite floating-point values.")
        key_padding_mask = None
        if context_mask is not None:
            if context_mask.shape != (batch, context_length) or context_mask.dtype != torch.bool:
                raise ModalityAdapterError("context_mask must be boolean [B,T].")
            if not context_mask.any(dim=1).all():
                raise ModalityAdapterError("Every context sequence needs at least one valid token.")
            key_padding_mask = ~context_mask
        positions = torch.arange(target_length, device=context_tokens.device)
        queries = self.query_position(positions)[None, :, :].expand(batch, -1, -1)
        attended, _ = self.cross_attention(
            self.query_norm(queries),
            self.context_norm(context_tokens),
            self.context_norm(context_tokens),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden_states = queries + attended
        return hidden_states + self.mlp(self.output_norm(hidden_states))


class VideoPredictiveLearner(nn.Module):
    """Shared video encoder + stop-gradient target branch + latent predictor.

    Inputs are already decoded frame tensors. Context and target clips must be
    temporally ordered and use the same frame preprocessing and sampling policy.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        patch_size: int = 16,
        in_channels: int = 3,
        num_heads: int = 4,
        max_target_tokens: int = 4096,
        max_frames: int = 2048,
        max_patches_per_frame: int = 1024,
    ) -> None:
        super().__init__()
        self.encoder = VideoFrameEncoder(
            hidden_size,
            in_channels=in_channels,
            patch_size=patch_size,
            max_frames=max_frames,
            max_patches_per_frame=max_patches_per_frame,
        )
        self.predictor = CrossAttentionPredictor(
            hidden_size,
            num_heads=num_heads,
            max_target_tokens=max_target_tokens,
        )

    @staticmethod
    def _validate_temporal_order(
        context_times: torch.Tensor, target_times: torch.Tensor
    ) -> None:
        for name, times in (("context", context_times), ("target", target_times)):
            if not isinstance(times, torch.Tensor) or times.ndim not in (1, 2):
                raise ModalityAdapterError(f"{name} timestamps must be [T] or [B,T].")
            if not times.is_floating_point() or not torch.isfinite(times).all():
                raise ModalityAdapterError(f"{name} timestamps must be finite floating-point values.")
            if torch.any(times < 0):
                raise ModalityAdapterError(f"{name} timestamps cannot be negative.")
            if times.shape[-1] < 1:
                raise ModalityAdapterError(f"{name} timestamps cannot be empty.")
            if times.shape[-1] > 1 and torch.any(times[..., 1:] <= times[..., :-1]):
                raise ModalityAdapterError(f"{name} timestamps must be strictly increasing.")
        if context_times.ndim != target_times.ndim:
            raise ModalityAdapterError("Context and target timestamp ranks must match.")
        if context_times.ndim == 2 and context_times.shape[0] != target_times.shape[0]:
            raise ModalityAdapterError("Context and target timestamp batches must match.")
        if not torch.all(context_times[..., -1] < target_times[..., 0]):
            raise ModalityAdapterError("Target clip must occur strictly after the context clip.")

    def forward(
        self,
        context_frames: torch.Tensor,
        target_frames: torch.Tensor,
        *,
        context_timestamps_seconds: torch.Tensor,
        target_timestamps_seconds: torch.Tensor,
        target_mask: torch.Tensor | None = None,
    ) -> PredictiveVideoOutput:
        if context_frames.ndim != 5 or target_frames.ndim != 5:
            raise ModalityAdapterError("Context and target frames must be [B,T,C,H,W].")
        if context_frames.shape[0] != target_frames.shape[0]:
            raise ModalityAdapterError("Context and target clips must have equal batch sizes.")
        if context_frames.shape[2:] != target_frames.shape[2:]:
            raise ModalityAdapterError("Context and target frames must share channel and image dimensions.")
        if context_frames.device != target_frames.device or context_frames.dtype != target_frames.dtype:
            raise ModalityAdapterError("Context and target frames must share device and dtype.")
        self._validate_temporal_order(
            context_timestamps_seconds, target_timestamps_seconds
        )
        if context_timestamps_seconds.shape[-1] != context_frames.shape[1]:
            raise ModalityAdapterError("Context timestamps must match the context frame count.")
        if target_timestamps_seconds.shape[-1] != target_frames.shape[1]:
            raise ModalityAdapterError("Target timestamps must match the target frame count.")
        if context_timestamps_seconds.ndim == 2:
            if context_timestamps_seconds.shape[0] != context_frames.shape[0]:
                raise ModalityAdapterError("Context timestamp batch does not match frames.")
            if target_timestamps_seconds.shape[0] != target_frames.shape[0]:
                raise ModalityAdapterError("Target timestamp batch does not match frames.")

        context = self.encoder(
            context_frames, timestamps_seconds=context_timestamps_seconds
        )
        # The target encoder shares weights but is intentionally not differentiated.
        with torch.no_grad():
            target = self.encoder(
                target_frames, timestamps_seconds=target_timestamps_seconds
            )
        predictions = self.predictor(
            context.embeddings,
            target_length=target.embeddings.shape[1],
            context_mask=context.attention_mask,
        )
        loss = latent_prediction_loss(
            predictions, target.embeddings, mask=target_mask
        )
        return PredictiveVideoOutput(predictions, target.embeddings, loss)
