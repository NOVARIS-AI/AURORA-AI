import json

import pytest
import torch

from aurora import AuroraTransformer, ModelConfig
from aurora.conversations import (
    eligible_chat_starts,
    evaluate_chat_loss,
    get_chat_batch,
    load_chat_corpus,
    conversation_fingerprints,
    validate_disjoint_conversations,
)


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def sample_messages():
    return {"messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there!"},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]}


def test_load_chat_corpus_masks_user_text_and_trains_on_assistant_text(tmp_path):
    path = tmp_path / "chat.jsonl"
    write_jsonl(path, [sample_messages()])
    tokens, mask = load_chat_corpus(path)
    decoded = bytes(tokens.tolist()).decode("utf-8")
    assert "User: Hi" in decoded
    assert "AURORA: Hello there!" in decoded
    hello_start = decoded.index("Hello there!")
    assert mask[hello_start:hello_start + len("Hello there!")].all()
    user_start = decoded.index("Hi")
    assert not mask[user_start:user_start + len("Hi")].any()


def test_load_chat_corpus_rejects_invalid_turn_order(tmp_path):
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [{"messages": [
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Hi"},
    ]}])
    with pytest.raises(ValueError, match="alternate"):
        load_chat_corpus(path)


def test_load_chat_corpus_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_chat_corpus(path)


def test_chat_batch_masks_non_assistant_targets(tmp_path):
    path = tmp_path / "chat.jsonl"
    write_jsonl(path, [sample_messages()] * 4)
    tokens, mask = load_chat_corpus(path)
    starts = eligible_chat_starts(mask, block_size=24)
    x, y = get_chat_batch(tokens, mask, starts, 3, 24, "cpu")
    assert x.shape == (3, 24)
    assert y.shape == (3, 24)
    assert (y == -100).any()
    assert (y != -100).any()


def test_assistant_loss_evaluation_counts_only_masked_targets(tmp_path):
    path = tmp_path / "chat.jsonl"
    write_jsonl(path, [sample_messages()] * 4)
    tokens, mask = load_chat_corpus(path)
    config = ModelConfig(block_size=16, d_model=16, n_heads=2, n_layers=1, dropout=0.0)
    model = AuroraTransformer(config)
    loss, count = evaluate_chat_loss(model, tokens, mask, 16, "cpu", batch_size=4)
    assert count > 0
    assert torch.isfinite(torch.tensor(loss))


def test_eligible_starts_rejects_no_assistant_targets():
    with pytest.raises(ValueError, match="No assistant"):
        eligible_chat_starts(torch.zeros(40, dtype=torch.bool), 8)


def test_conversation_fingerprints_ignore_json_key_order_and_outer_whitespace(tmp_path):
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    train.write_text(json.dumps(sample_messages()) + "\n", encoding="utf-8")
    row = sample_messages()
    row["messages"][0]["content"] = " Hi "
    evaluation.write_text(json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")
    assert conversation_fingerprints(train) == conversation_fingerprints(evaluation)
    with pytest.raises(ValueError, match="share 1 identical"):
        validate_disjoint_conversations(train, evaluation)


def test_disjoint_conversation_split_accepts_distinct_records(tmp_path):
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    write_jsonl(train, [sample_messages()])
    other = {"messages": [
        {"role": "user", "content": "What is photosynthesis?"},
        {"role": "assistant", "content": "A process used by plants."},
    ]}
    write_jsonl(evaluation, [other])
    assert validate_disjoint_conversations(train, evaluation) == (1, 1, 0)
