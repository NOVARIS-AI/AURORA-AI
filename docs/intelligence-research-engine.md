# AURORA Intelligence Research Engine

## Purpose

The research engine makes model-development decisions measurable. It currently runs a narrow, reproducible byte-level language-modelling benchmark and compares each checkpoint with two transparent baselines:

1. **Uniform baseline:** assigns equal probability to all 256 byte values.
2. **Training-unigram baseline:** estimates byte probabilities from the training corpus using add-one smoothing, without using context.

AURORA is evaluated on a separate corpus. The benchmark reports cross-entropy in nats per byte, perplexity, relative improvement over baselines, parameter count, model configuration, checkpoint hash, dataset hashes, and execution device.

These metrics measure next-byte prediction only. They are not scores for general intelligence, reasoning, factuality, or tool-use ability.

## Run a benchmark

After training a checkpoint, provide the exact training corpus and a separate held-out evaluation corpus:

```bash
python scripts/research.py run \
  --checkpoint checkpoints/aurora-0.1.pt \
  --train-data path/to/training.txt \
  --eval-data path/to/held-out.txt \
  --registry experiments/research.jsonl
```

The training corpus must match the hash recorded in the checkpoint when that metadata exists. Training and evaluation corpora must have different content. This exact-hash check does not detect partial overlap; provenance and split discipline remain essential.

## Compare experiments

```bash
python scripts/research.py report \
  --registry experiments/research.jsonl \
  --output experiments/research-report.md
```

The report separates records into comparison groups by evaluation-data SHA-256 and tokenizer. Results from different groups are not ranked against each other.

## Architecture experiments

The `configs/research-small.json`, `configs/research-medium.json`, and `configs/research-deep.json` files provide starting configurations for controlled comparisons.

For a fair architecture experiment:
- Keep the training and evaluation corpora identical.
- Keep tokenizer, context length, seed, optimiser, learning rate, and training-token budget fixed unless that is the variable under study.
- Compare parameter counts and runtime alongside loss.
- Repeat with multiple seeds before drawing conclusions.
- Record provenance and verify dataset permissions.
- Do not infer capability from parameter count alone.

The supplied configs are experiment starting points, not claims that one architecture is superior. The larger variants may require more compute and memory.

## Current limitations

- The benchmark is byte-level and has no semantic task suite yet.
- The unigram baseline is context-free and is not a strong language model.
- Exact hashes detect identical files, not copied passages or other partial overlap.
- The registry is a local JSONL file; it is not a distributed experiment database.
- No automatic training from tool observations or unverified experience is permitted.
- External AI-provider APIs are not called by this subsystem.
