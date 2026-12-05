import pytest
import torch

from aurora.data import split_tokens


def test_split_is_ordered_and_keeps_context_gap():
    tokens = torch.arange(1000)
    train, validation = split_tokens(tokens, validation_fraction=0.2, block_size=32)
    assert train[-1].item() < validation[0].item()
    assert validation[0].item() - train[-1].item() == 33


def test_split_rejects_too_small_corpus():
    with pytest.raises(ValueError):
        split_tokens(torch.arange(30), validation_fraction=0.1, block_size=16)


def test_split_rejects_non_vector_input():
    with pytest.raises(ValueError):
        split_tokens(torch.zeros((2, 20), dtype=torch.long), block_size=4)
