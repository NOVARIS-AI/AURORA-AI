# Training, Validation, and Experiment Records

AURORA's baseline trainer now creates an ordered train/validation split, evaluates both partitions periodically, and records the data SHA-256, configuration, seed, device, elapsed time, and metric history.

## Run a training experiment

```bash
python scripts/train.py --data path/to/permitted_corpus.txt --steps 1000
```

Outputs:
- `checkpoints/aurora-0.1.pt`: model weights and metadata (local artifact; do not commit to Git).
- `experiments/latest.json`: experiment manifest and loss history (review it before publishing).

The corpus is not copied into the repository. Before sharing results, document the dataset's source, licence, and permission in the experiment record.

## Evaluate on a separate corpus

```bash
python scripts/evaluate.py --checkpoint checkpoints/aurora-0.1.pt --data path/to/held_out_corpus.txt
```

The evaluation corpus must not overlap with training material. The reported metric is byte-level cross-entropy/perplexity; it is not a complete measure of intelligence or reasoning.

## Reproducibility checklist

- Keep the seed, source commit, model configuration, and data hash.
- Preserve a held-out corpus that is never used for training or tuning.
- Compare runs only when tokenisation and evaluation data are identical.
- Record runtime and device; free cloud hardware can vary.
- Never upload private, restricted, or unlicensed datasets.
