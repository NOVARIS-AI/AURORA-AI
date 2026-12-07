"""First trainable modality encoders for AURORA's shared-backbone experiments.

These are small research baselines, not production-quality perception systems.
Inputs are tensors already decoded by trusted dataset adapters. The encoders
preserve sequence structure but do not perform semantic alignment or data governance.
"""
from __future__ import annotations

import torch
from torch import nn

from aurora.multimodal_adapters import EncodedModality, ModalityAdapterError


class ImagePatchEncoder(nn.Module):
    """Patchify images and project patches into the shared hidden dimension."""

    def __init__(self, hidden_size: int, *, in_channels: int = 3, patch_size: int = 16,
                 max_patches: int = 4096) -> None:
        super().__init__()
        if min(hidden_size, in_channels, patch_size, max_patches) < 1:
            raise ValueError("Encoder dimensions must be positive.")
        self.patch_size = patch_size
        self.projection = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size,
                                    stride=patch_size, bias=True)
        self.position = nn.Embedding(max_patches, hidden_size)
        self.max_patches = max_patches

    def forward(self, images: torch.Tensor) -> EncodedModality:
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ModalityAdapterError("Images must have shape [batch, channels, height, width].")
        if not images.is_floating_point() or not torch.isfinite(images).all():
            raise ModalityAdapterError("Images must be finite floating-point tensors.")
        patches = self.projection(images).flatten(2).transpose(1, 2)
        batch, count, _ = patches.shape
        if count < 1 or count > self.max_patches:
            raise ModalityAdapterError(f"Image patch count must be in [1, {self.max_patches}].")
        positions = torch.arange(count, device=images.device)
        embeddings = patches + self.position(positions)[None, :, :]
        return EncodedModality(
            "images_and_diagrams", embeddings,
            torch.ones((batch, count), dtype=torch.bool, device=images.device),
        )


class AudioFrameEncoder(nn.Module):
    """Convert waveform windows into a sequence of learned acoustic frame embeddings."""

    def __init__(self, hidden_size: int, *, in_channels: int = 1,
                 frame_size: int = 400, hop_size: int = 160,
                 max_frames: int = 8192) -> None:
        super().__init__()
        if min(hidden_size, in_channels, frame_size, hop_size, max_frames) < 1:
            raise ValueError("Encoder dimensions must be positive.")
        self.frame_size = frame_size
        self.hop_size = hop_size
        self.projection = nn.Conv1d(in_channels, hidden_size, kernel_size=frame_size,
                                    stride=hop_size, bias=True)
        self.position = nn.Embedding(max_frames, hidden_size)
        self.max_frames = max_frames

    def forward(self, waveform: torch.Tensor, *, sample_rate_hz: int) -> EncodedModality:
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
            raise ModalityAdapterError("Audio must have shape [batch, channels, samples].")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz <= 0:
            raise ModalityAdapterError("sample_rate_hz must be a positive integer.")
        if not waveform.is_floating_point() or not torch.isfinite(waveform).all():
            raise ModalityAdapterError("Audio must be finite floating-point tensors.")
        if waveform.shape[-1] < self.frame_size:
            raise ModalityAdapterError("Audio is shorter than one encoder frame.")
        frames = self.projection(waveform).transpose(1, 2)
        batch, count, _ = frames.shape
        if count > self.max_frames:
            raise ModalityAdapterError(f"Audio frame count exceeds {self.max_frames}.")
        positions = torch.arange(count, device=waveform.device)
        embeddings = frames + self.position(positions)[None, :, :]
        times = (positions.to(torch.float32) * self.hop_size / sample_rate_hz)
        return EncodedModality(
            "audio_and_speech", embeddings,
            torch.ones((batch, count), dtype=torch.bool, device=waveform.device),
            timestamps_seconds=times,
            segment_metadata={"sample_rate_hz": sample_rate_hz, "frame_size": self.frame_size,
                              "hop_size": self.hop_size},
        )


class SensorSequenceEncoder(nn.Module):
    """Project typed numeric sensor/time-series features into shared token embeddings."""

    def __init__(self, feature_count: int, hidden_size: int, *, max_steps: int = 16384) -> None:
        super().__init__()
        if min(feature_count, hidden_size, max_steps) < 1:
            raise ValueError("Encoder dimensions must be positive.")
        self.feature_count = feature_count
        self.projection = nn.Linear(feature_count, hidden_size)
        self.position = nn.Embedding(max_steps, hidden_size)
        self.max_steps = max_steps

    def forward(self, values: torch.Tensor, *, timestamps_seconds: torch.Tensor | None = None,
                units: str | None = None) -> EncodedModality:
        if not isinstance(values, torch.Tensor) or values.ndim != 3:
            raise ModalityAdapterError("Sensor values must have shape [batch, time, features].")
        batch, steps, features = values.shape
        if features != self.feature_count or steps < 1 or steps > self.max_steps:
            raise ModalityAdapterError("Sensor feature count or sequence length is invalid.")
        if not values.is_floating_point() or not torch.isfinite(values).all():
            raise ModalityAdapterError("Sensor values must be finite floating-point tensors.")
        positions = torch.arange(steps, device=values.device)
        embeddings = self.projection(values) + self.position(positions)[None, :, :]
        if timestamps_seconds is not None:
            if timestamps_seconds.shape not in {(steps,), (batch, steps)}:
                raise ModalityAdapterError("Sensor timestamps must have shape [time] or [batch, time].")
            if not timestamps_seconds.is_floating_point() or not torch.isfinite(timestamps_seconds).all():
                raise ModalityAdapterError("Sensor timestamps must be finite floating-point values.")
            if torch.any(timestamps_seconds < 0):
                raise ModalityAdapterError("Sensor timestamps cannot be negative.")
        metadata = {"feature_count": features}
        if units is not None:
            metadata["units"] = units
        return EncodedModality(
            "scientific_and_sensor_data", embeddings,
            torch.ones((batch, steps), dtype=torch.bool, device=values.device),
            timestamps_seconds=timestamps_seconds,
            segment_metadata=metadata,
        )


class VideoFrameEncoder(nn.Module):
    """Encode each video frame as image patches and retain per-patch frame timestamps."""

    def __init__(self, hidden_size: int, *, in_channels: int = 3, patch_size: int = 16,
                 max_patches_per_frame: int = 1024, max_frames: int = 2048) -> None:
        super().__init__()
        self.image_encoder = ImagePatchEncoder(
            hidden_size, in_channels=in_channels, patch_size=patch_size,
            max_patches=max_patches_per_frame,
        )
        self.frame_position = nn.Embedding(max_frames, hidden_size)
        self.max_frames = max_frames

    def forward(self, frames: torch.Tensor, *, timestamps_seconds: torch.Tensor) -> EncodedModality:
        if not isinstance(frames, torch.Tensor) or frames.ndim != 5:
            raise ModalityAdapterError("Video frames must have shape [batch, frames, channels, height, width].")
        batch, frame_count, channels, height, width = frames.shape
        if frame_count < 1 or frame_count > self.max_frames:
            raise ModalityAdapterError(f"Video frame count must be in [1, {self.max_frames}].")
        if timestamps_seconds.shape not in {(frame_count,), (batch, frame_count)}:
            raise ModalityAdapterError("Video timestamps must have shape [frames] or [batch, frames].")
        if not timestamps_seconds.is_floating_point() or not torch.isfinite(timestamps_seconds).all():
            raise ModalityAdapterError("Video timestamps must be finite floating-point values.")
        if torch.any(timestamps_seconds < 0):
            raise ModalityAdapterError("Video timestamps cannot be negative.")
        encoded = self.image_encoder(frames.reshape(batch * frame_count, channels, height, width))
        patch_count = encoded.embeddings.shape[1]
        frame_ids = torch.arange(frame_count, device=frames.device)
        frame_bias = self.frame_position(frame_ids).repeat_interleave(patch_count, dim=0)
        tokens = encoded.embeddings.reshape(batch, frame_count * patch_count, -1)
        tokens = tokens + frame_bias[None, :, :]
        if timestamps_seconds.ndim == 1:
            times = timestamps_seconds.to(device=frames.device).repeat_interleave(patch_count)
        else:
            times = timestamps_seconds.to(device=frames.device).repeat_interleave(patch_count, dim=1)
        return EncodedModality(
            "video_and_temporal_events", tokens,
            torch.ones((batch, frame_count * patch_count), dtype=torch.bool, device=frames.device),
            timestamps_seconds=times,
            segment_metadata={"frame_count": frame_count, "patches_per_frame": patch_count},
        )
