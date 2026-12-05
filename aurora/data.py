"""Dataset utilities for leakage-aware contiguous language-model splits."""

import torch


def split_tokens(
    tokens: torch.Tensor,
    validation_fraction: float = 0.1,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a token stream in order, keeping a context-sized gap at the boundary.

    The gap prevents a training window from sharing target bytes with a
    validation window. Both partitions must support at least one full sequence.
    """
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    if block_size < 1:
        raise ValueError("block_size must be positive")

    boundary = int(tokens.numel() * (1.0 - validation_fraction))
    train_end = boundary - block_size
    if train_end <= block_size or tokens.numel() - boundary <= block_size:
        raise ValueError(
            "Corpus is too short for this block_size and validation_fraction; "
            "provide more text or reduce block_size."
        )
    return tokens[:train_end], tokens[boundary:]
