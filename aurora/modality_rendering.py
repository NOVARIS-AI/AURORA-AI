"""Deterministic assembly helpers for model-native image and video patch tensors.

These functions create pixel tensors only; image/video codecs and file writing
remain explicit downstream operations.
"""
from __future__ import annotations

import torch

from aurora.multimodal_generation import GenerationError


def assemble_image_patches(
    patches: torch.Tensor, *, grid_height: int, grid_width: int
) -> torch.Tensor:
    """Convert [B,N,C,P,P] raster-ordered patches into [B,C,H,W] pixels."""
    if not isinstance(patches, torch.Tensor) or patches.ndim != 5:
        raise GenerationError("patches must have shape [B,N,C,P,P].")
    batch, count, channels, patch_h, patch_w = patches.shape
    if min(batch, count, channels, patch_h, patch_w) < 1:
        raise GenerationError("Patch dimensions must be non-zero.")
    if isinstance(grid_height, bool) or isinstance(grid_width, bool):
        raise GenerationError("Patch grid dimensions must be positive integers.")
    if not isinstance(grid_height, int) or not isinstance(grid_width, int):
        raise GenerationError("Patch grid dimensions must be positive integers.")
    if grid_height < 1 or grid_width < 1 or grid_height * grid_width != count:
        raise GenerationError("Patch grid must be positive and match the patch count.")
    return (
        patches.reshape(batch, grid_height, grid_width, channels, patch_h, patch_w)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(batch, channels, grid_height * patch_h, grid_width * patch_w)
    )


def assemble_video_patches(
    patches: torch.Tensor, *, grid_height: int, grid_width: int
) -> torch.Tensor:
    """Convert [B,T,N,C,P,P] patches into [B,T,C,H,W] frame tensors."""
    if not isinstance(patches, torch.Tensor) or patches.ndim != 6:
        raise GenerationError("video patches must have shape [B,T,N,C,P,P].")
    batch, frames, count, channels, patch_h, patch_w = patches.shape
    if min(batch, frames, count, channels, patch_h, patch_w) < 1:
        raise GenerationError("Video patch dimensions must be non-zero.")
    if (not isinstance(grid_height, int) or isinstance(grid_height, bool)
            or not isinstance(grid_width, int) or isinstance(grid_width, bool)
            or grid_height < 1 or grid_width < 1
            or grid_height * grid_width != count):
        raise GenerationError("Video patch grid must be positive and match patches per frame.")
    return (
        patches.reshape(batch, frames, grid_height, grid_width, channels, patch_h, patch_w)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(batch, frames, channels, grid_height * patch_h, grid_width * patch_w)
    )
