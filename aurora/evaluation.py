"""Deterministic next-token evaluation primitives."""

import torch
from torch import nn


@torch.no_grad()
def evaluate_next_token_loss(
    model: nn.Module,
    tokens: torch.Tensor,
    block_size: int,
    device: torch.device | str | None = None,
) -> tuple[float, int]:
    """Evaluate every next-token target once, in corpus order.

    The input is chunked into contexts no longer than block_size. The target
    sequence is shifted by one token, so the final target in each chunk is
    the first token immediately after that chunk's input context.
    """
    if tokens.ndim != 1:
        raise ValueError("tokens must be a one-dimensional tensor")
    if tokens.dtype != torch.long:
        raise ValueError("tokens must use torch.long token IDs")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    target_count = int(tokens.numel()) - 1
    if target_count < 1:
        raise ValueError("Evaluation corpus must contain at least two tokens")

    evaluation_device = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    try:
        for start in range(0, target_count, block_size):
            length = min(block_size, target_count - start)
            inputs = tokens[start : start + length].unsqueeze(0).to(evaluation_device)
            targets = tokens[start + 1 : start + length + 1].unsqueeze(0).to(evaluation_device)
            _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("Model did not return a loss when targets were supplied")
            weighted_loss += float(loss.item()) * length
    finally:
        model.train(was_training)

    return weighted_loss / target_count, target_count
