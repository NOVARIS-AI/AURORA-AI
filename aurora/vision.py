"""AURORA's first trainable image patch encoder.

This is a small Vision Transformer-style encoder scaffold. It converts image
tensors into a sequence of learned patch features for the shared backbone.
It is randomly initialised and requires training; it is not a pretrained vision
model and does not claim useful image understanding before training.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class AuroraVisionEncoder(nn.Module):
    """Encode RGB image tensors as a class token plus patch feature sequence."""

    def __init__(
        self,
        *,
        image_size: int = 128,
        patch_size: int = 16,
        embed_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if image_size < 1 or patch_size < 1 or image_size % patch_size:
            raise ValueError("image_size must be positive and divisible by patch_size.")
        if embed_dim < 1:
            raise ValueError("embed_dim must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = image_size // patch_size
        self.patch_embedding = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )
        token_count = self.grid_size * self.grid_size
        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, token_count + 1, embed_dim)
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise learnable visual tokens and patch projection."""
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.kaiming_normal_(
            self.patch_embedding.weight,
            mode="fan_out",
            nonlinearity="relu",
        )
        if self.patch_embedding.bias is not None:
            nn.init.zeros_(self.patch_embedding.bias)

    def _position_for_grid(self, height: int, width: int) -> torch.Tensor:
        """Interpolate learned 2D patch positions for a supported image size."""
        base = self.position_embedding[:, 1:, :]
        base = base.reshape(
            1, self.grid_size, self.grid_size, self.embed_dim
        ).permute(0, 3, 1, 2)
        resized = F.interpolate(
            base,
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )
        patch_positions = resized.flatten(2).transpose(1, 2)
        return torch.cat([self.position_embedding[:, :1, :], patch_positions], dim=1)

    def forward(self, images: torch.Tensor, *, patch_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return [batch, 1 + patch_count, embed_dim] visual features.

        Input must be floating point RGB tensors shaped [B, 3, H, W].
        Callers are responsible for consistent image resizing and normalisation.
        """
        if images.ndim != 4 or images.size(1) != 3:
            raise ValueError("images must have shape [batch, 3, height, width].")
        if not images.is_floating_point():
            raise ValueError("images must be a floating-point tensor.")
        batch, _, height, width = images.shape
        if batch < 1 or height < 1 or width < 1:
            raise ValueError("Image batch and dimensions must be non-empty.")
        if height > self.image_size or width > self.image_size:
            raise ValueError(
                f"Image dimensions must not exceed configured image_size={self.image_size}."
            )
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Image height and width must be divisible by patch_size.")
        if not torch.isfinite(images).all():
            raise ValueError("images must contain only finite values.")

        patches = self.patch_embedding(images)
        patches = patches.flatten(2).transpose(1, 2)
        if patch_mask is not None:
            if patch_mask.shape != patches.shape[:2] or patch_mask.dtype != torch.bool:
                raise ValueError("patch_mask must be boolean [batch, patch_count].")
            if not patch_mask.any():
                raise ValueError("patch_mask must mask at least one patch.")
            patches = torch.where(
                patch_mask.unsqueeze(-1),
                self.mask_token.expand(batch, patches.size(1), -1),
                patches,
            )
        cls = self.class_token.expand(batch, -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        positions = self._position_for_grid(
            height // self.patch_size,
            width // self.patch_size,
        )
        return self.norm(self.dropout(tokens + positions))
