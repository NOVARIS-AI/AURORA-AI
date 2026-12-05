"""Conversation-data preparation for assistant-only supervised fine-tuning.

The corpus format is JSON Lines. Each line contains a messages array with
alternating user and assistant turns. Only assistant response bytes contribute
to the training loss; user prompts are context, not prediction targets.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from aurora import ByteTokenizer


def load_chat_corpus(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load validated conversations into byte tokens and an assistant-target mask.

    Conversations are separated by a plain-text boundary. The returned mask
    has one boolean per token; True marks bytes in assistant responses (and
    their terminating newline) that should be predicted during fine-tuning.
    """
    source = Path(path)
    token_parts: list[list[int]] = []
    mask_parts: list[list[bool]] = []
    tokenizer = ByteTokenizer()
    raw = source.read_text(encoding="utf-8")
    if not raw.strip():
        raise ValueError(f"Chat corpus is empty: {source}")

    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            raise ValueError(f"Line {line_number} must contain a messages array")

        messages = record["messages"]
        if len(messages) < 2 or len(messages) % 2 != 0:
            raise ValueError(
                f"Line {line_number} must contain complete user/assistant turn pairs"
            )

        text_parts = ["AURORA conversation\n"]
        target_parts: list[bool] = [False] * len(tokenizer.encode(text_parts[0]))
        expected_role = "user"
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(f"Line {line_number} contains a malformed message")
            role = message.get("role")
            content = message.get("content")
            if role != expected_role:
                raise ValueError(
                    f"Line {line_number} must alternate user and assistant messages; "
                    f"expected {expected_role!r}"
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"Line {line_number} contains empty or non-text content")
            if role == "user":
                segment = f"User: {content.strip()}\nAURORA: "
                text_parts.append(segment)
                target_parts.extend([False] * len(tokenizer.encode(segment)))
                expected_role = "assistant"
            else:
                segment = content.strip() + "\n"
                text_parts.append(segment)
                target_parts.extend([True] * len(tokenizer.encode(segment)))
                expected_role = "user"

        if expected_role != "user":
            raise ValueError(f"Line {line_number} must end with an assistant response")
        separator = "\n"
        text_parts.append(separator)
        target_parts.extend([False] * len(tokenizer.encode(separator)))
        encoded = tokenizer.encode("".join(text_parts))
        if len(encoded) != len(target_parts):
            raise RuntimeError("Internal token/mask length mismatch")
        token_parts.append(encoded)
        mask_parts.append(target_parts)

    if not token_parts:
        raise ValueError(f"No conversations found in {source}")
    all_tokens = [token for part in token_parts for token in part]
    all_mask = [value for part in mask_parts for value in part]
    if not any(all_mask):
        raise ValueError("Chat corpus contains no assistant response targets")
    return torch.tensor(all_tokens, dtype=torch.long), torch.tensor(all_mask, dtype=torch.bool)


def eligible_chat_starts(target_mask: torch.Tensor, block_size: int) -> torch.Tensor:
    """Return starts whose next-token window contains at least one assistant target."""
    if target_mask.ndim != 1 or target_mask.dtype != torch.bool:
        raise ValueError("target_mask must be a one-dimensional boolean tensor")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if target_mask.numel() <= block_size:
        raise ValueError("Chat corpus must contain more tokens than block_size")
    windows = target_mask.unfold(0, block_size + 1, 1)[:, 1:]
    starts = torch.nonzero(windows.any(dim=1), as_tuple=False).flatten()
    if starts.numel() == 0:
        raise ValueError("No assistant response targets fit inside the model context")
    return starts


def get_chat_batch(
    tokens: torch.Tensor,
    target_mask: torch.Tensor,
    starts: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample context windows and mask user/prompt bytes with ignore_index=-100."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if tokens.ndim != 1 or target_mask.shape != tokens.shape:
        raise ValueError("tokens and target_mask must be matching one-dimensional tensors")
    if starts.numel() == 0:
        raise ValueError("At least one eligible chat window is required")
    chosen = starts[torch.randint(0, starts.numel(), (batch_size,))]
    inputs = torch.stack([tokens[int(s):int(s) + block_size] for s in chosen])
    targets = torch.stack([tokens[int(s) + 1:int(s) + block_size + 1] for s in chosen]).clone()
    masks = torch.stack([target_mask[int(s) + 1:int(s) + block_size + 1] for s in chosen])
    targets[~masks] = -100
    return inputs.to(device), targets.to(device)


@torch.no_grad()
def evaluate_chat_loss(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    target_mask: torch.Tensor,
    block_size: int,
    device: torch.device | str,
    batch_size: int = 16,
) -> tuple[float, int]:
    """Score each eligible assistant byte once with its full preceding context."""
    import torch.nn.functional as F

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if tokens.ndim != 1 or target_mask.shape != tokens.shape:
        raise ValueError("tokens and target_mask must be matching one-dimensional tensors")
    if tokens.numel() <= block_size:
        raise ValueError("Chat corpus must contain more tokens than block_size")

    windows = tokens.unfold(0, block_size + 1, 1)
    target_windows = target_mask.unfold(0, block_size + 1, 1)
    eligible = target_windows[:, -1]
    indices = torch.nonzero(eligible, as_tuple=False).flatten()
    if indices.numel() == 0:
        raise ValueError("No assistant targets have a full context window")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    try:
        for offset in range(0, indices.numel(), batch_size):
            batch_indices = indices[offset:offset + batch_size]
            batch = windows[batch_indices]
            inputs = batch[:, :-1].to(device)
            targets = batch[:, -1].to(device)
            logits, _ = model(inputs)
            loss = F.cross_entropy(logits[:, -1, :], targets, reduction="sum")
            total_loss += float(loss.item())
    finally:
        model.train(was_training)
    return total_loss / int(indices.numel()), int(indices.numel())
