# AURORA Architecture Laboratory

## What it does

The Architecture Laboratory runs repeatable training-and-evaluation sweeps over the existing model configuration files. It is deliberately an experiment runner, not an automatic architecture-discovery claim.

The first candidates vary model width and depth:

- `configs/research-small.json`
- `configs/research-medium.json`
- `configs/research-deep.json`

The current Transformer implementation still uses the same decoder-only block design, learned positional embeddings, GELU feed-forward network, pre-normalisation and tied token/output embeddings. These configurations compare scale (width/depth), not fundamentally different attention algorithms or positional-encoding families.

## Run a controlled sweep

Use permitted UTF-8 training data and a separate evaluation corpus:

```bash
python scripts/architecture_lab.py \
  --train-data data/train.txt \
  --eval-data data/held-out.txt \
  --config configs/research-small.json \
  --config configs/research-medium.json \
  --config configs/research-deep.json \
  --steps 1000 \
  --batch-size 8 \
  --seed 42 \
  --learning-rate 0.0003 \
  --data-source "documented source" \
  --data-license "documented licence" \
  --data-permission "permission basis"
```

The runner applies the same seed, step count, batch size and learning rate to every candidate, then benchmarks each saved checkpoint against the same training and evaluation files. It records config and dataset hashes, checkpoint hashes, parameter counts and benchmark metrics in a JSONL registry.

## Scientific controls and limitations

- Use identical training and evaluation corpora for all candidates.
- Keep tokenizer, context length, optimiser and training-token budget fixed unless intentionally testing one of them.
- This runner currently shares seed, steps, batch size and learning rate. Config files may still vary context length and model dimensions; inspect them before comparing.
- Equal steps and batch size do **not** mean equal FLOPs, tokens processed, memory use or wall-clock compute. Record and compare runtime separately.
- A single seed is a pilot, not a robust conclusion. Repeat promising candidates across multiple seeds.
- The current benchmark measures byte-level next-token prediction only. It is not a reasoning or general-intelligence test.
- The existing architecture family is not yet a sweep over alternative attention, positional encoding, normalisation or feed-forward designs. Those require explicit model implementation and independent correctness tests before inclusion.
- The runner uses local training and evaluation code; it does not call external model-provider APIs.

Outputs are written under `experiments/architecture-lab/`, which should remain outside ordinary Git history.
