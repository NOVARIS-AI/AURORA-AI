"""Deterministic sliding-window next-token evaluation primitives."""

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def evaluate_next_token_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    block_size: int,
    device: torch.device | str | None = None,
    batch_size: int = 16,
) -> tuple[float, int]:
    """Score each eligible next-token target once with a full context window.

    The first block_size tokens are warm-up context and are not scored. Each
    subsequent target is paired with exactly the block_size tokens immediately
    before it. Sliding windows are batched for efficient evaluation.
    """
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if tokens.dtype != torch.long:
        raise ValueError("tokens must use torch.long token IDs")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if tokens.numel() <= block_size:
        raise ValueError(
            "Evaluation corpus must contain more tokens than block_size "
            "so at least one full-context target can be scored"
        )

    if device is not None:
        evaluation_device = torch.device(device)
    else:
        try:
            evaluation_device = next(model.parameters()).device
        except StopIteration:
            evaluation_device = tokens.device

    # Each row is [B context tokens, 1 target token]. Sliding by one means
    # every scored target has its immediately preceding full context.
    windows = tokens.unfold(0, block_size + 1, 1)
    target_count = int(windows.size(0))
    was_training = model.training
    model.eval()
    total_loss = 0.0
    try:
        for start in range(0, target_count, batch_size):
            batch = windows[start : start + batch_size]
            inputs = batch[:, :-1].to(evaluation_device)
            targets = batch[:, -1].to(evaluation_device)
            logits, _ = model(inputs)
            last_logits = logits[:, -1, :]
            batch_loss = F.cross_entropy(last_logits, targets, reduction="sum")
            total_loss += float(batch_loss.item())
    finally:
        model.train(was_training)

    return total_loss / target_count, target_count
