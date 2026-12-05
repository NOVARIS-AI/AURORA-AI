# AURORA supervised chat fine-tuning

This stage adds a training path for dialogue behaviour without replacing the
base pretraining path or adding an external model API.

## Dataset format

Use UTF-8 JSON Lines. Each non-empty line is one conversation:

```json
{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello there!"}]}
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
```

Messages must alternate user, assistant and end with an assistant response.
Use separate training and held-out validation files. The fine-tuner rejects
identical file contents, but hashes cannot detect partial overlap; curate the
split at the conversation level.

Only assistant response bytes contribute to the fine-tuning loss. User
messages and prompt formatting remain visible as context but are masked from
the loss with PyTorch's ignore index. This avoids teaching the model to
imitate user prompts as assistant answers.

## Run

First create a base checkpoint using the normal pretraining command. Then:

```bash
python scripts/finetune_chat.py \
  --base-checkpoint checkpoints/aurora-0.1.pt \
  --train-data data/chat-train.jsonl \
  --eval-data data/chat-validation.jsonl \
  --steps 1000 \
  --data-source "documented dataset source" \
  --data-license "exact licence" \
  --data-permission "permission basis"
```

The default output is `checkpoints/aurora-chat-0.1.pt`. Start the local chat
interface with that checkpoint:

```bash
python scripts/chat.py --checkpoint checkpoints/aurora-chat-0.1.pt
```

## Important limitations

- This is assistant-only supervised fine-tuning over UTF-8 bytes, not a
  sophisticated dialogue architecture.
- The byte tokenizer has no dedicated end-of-turn token. The current training
  target includes the newline after each assistant response; generation still
  uses a token limit and does not have reliable semantic stopping.
- Small hand-written examples are smoke-test data, not enough to create a
  capable assistant. Do not use training loss alone as evidence of dialogue
  quality; evaluate on unseen conversations and task-specific tests.
- Dataset rights, privacy, quality and conversation-level split integrity
  must be checked before training or publishing results.
- The script trains AURORA's own checkpoint and makes no external provider API
  calls. It does not connect OpenClaw or any other agent software; that remains
  part of the later software-integration roadmap.
