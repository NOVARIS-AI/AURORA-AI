# Training, Validation, and Experiment Records

AURORA records the dataset hash, provenance fields, model configuration, seed, source revision when available, device, timing, and loss history for each training run.

## Run a training experiment

```bash
python scripts/train.py \
  --config configs/tiny.json \
  --data path/to/permitted_corpus.txt \
  --data-source "Dataset name and source URL" \
  --data-license "Exact licence identifier" \
  --data-permission "Why this use is permitted" \
  --steps 1000
```

The JSON config is validated strictly; unknown keys are rejected, and command-line flags override config values. If provenance fields are omitted, the run can still be used for local engineering experiments, but it is marked incomplete. Do not publish it as a rights-cleared training result until the dataset source, licence, and permission are verified.

Outputs:
- `checkpoints/aurora-0.1.pt`: model weights and metadata (local artifact; do not commit to Git).
- `experiments/latest.json`: experiment manifest and loss history (review it before publishing).

The corpus is not copied into the repository. Never upload private, restricted, or unlicensed datasets.

## Evaluate on an independent corpus

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/aurora-0.1.pt \
  --data path/to/held_out_corpus.txt
```

The evaluator uses sliding windows: the first block_size bytes provide warm-up context, and every later next-byte target is scored exactly once using its full preceding context window. Batches are processed deterministically. It rejects an evaluation file whose SHA-256 exactly matches the training corpus hash stored in the checkpoint. This exact-file check does not detect partial overlap; dataset provenance and split discipline remain necessary.

The reported metrics are byte-level cross-entropy (nats per byte) and byte-level perplexity. They are useful for comparing compatible models on the same evaluation data, but are not complete measures of intelligence, reasoning, factuality, or usefulness.

## Reproducibility checklist

- Keep the source revision, seed, model configuration, and data hash.
- Preserve a held-out corpus that is never used for training, prompt selection, or tuning.
- Compare runs only when tokenisation and evaluation data are identical.
- Record runtime and device; free cloud hardware can vary.
- Document dataset source, exact licence, and permission.
- Never upload private, restricted, or unlicensed datasets.
