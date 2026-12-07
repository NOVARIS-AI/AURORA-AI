# AURORA Foundation Data Pipeline

The first Data-to-Model preparation stage is available through
`scripts/prepare_foundation_dataset.py`.

It consumes an existing training manifest, corpus directory, exact-sample rights
receipt and a versioned SentencePiece model. It first calls the existing corpus
loader and rights gate; it does not create rights approvals. The input manifest
must already satisfy the trainer's schema and contain non-empty, source-isolated
train/validation/test splits.

## Example

```bash
python -m pip install -e '.[tokenization]'
python scripts/prepare_foundation_dataset.py \
  --manifest data/approved/manifest.json \
  --corpus-root data/approved \
  --rights-report data/approved/rights-receipt.json \
  --tokenizer-model artifacts/aurora-spm.model \
  --mixture-config configs/training-data-mixture.example.json \
  --output-dir data/prepared/foundation-v1
```

Optional evaluation fingerprint file format:

```json
{"sha256": ["<64-character SHA-256 digest>"]}
```

## Outputs

- `dataset-manifest.json`: prepared manifest preserving original splits and provenance.
- `training-rights-receipt.json`: exact subset of the externally supplied receipt for retained samples; this does not create new approvals.
- `dataset-fingerprint.json`: deterministic hash inputs for reproducibility.
- `mixture-simulation.json`: expected document-sampling shares implied by the configured weights.
- `duplicate-ledger.json`: exact and normalized-text duplicate provenance.
- `near-duplicate-review.json`: SimHash similarity flags; advisory only, never auto-dropped.
- `contamination-report.json`: evaluation fingerprint matches. Any match blocks manifest emission.
- `preparation-report.json`: token/language/source/split counts and rights receipt result.

Language labels come only from explicit `language` or `language_code` metadata;
otherwise they remain `und` (undetermined). No country or language is inferred.
The mixture configuration produces per-sample weights and a mathematical
simulation of expected document shares. The modern SentencePiece trainer now
consumes these weights when selecting training documents (weighted sampling with
replacement). Validation and test document selection remain uniform so metrics
are not biased by the training mixture. This integration is tested, but no
mixture-training experiment has yet been run.

To train from the prepared output, point the modern trainer at the prepared directory and its scoped receipt:

```bash
python scripts/train_modern_foundation.py \
  --config configs/model-modern-70m-research.json \
  --tokenizer-model artifacts/aurora-spm.model \
  --manifest data/prepared/foundation-v1/dataset-manifest.json \
  --corpus-root data/prepared/foundation-v1 \
  --rights-report data/prepared/foundation-v1/training-rights-receipt.json \
  --output-dir runs/aurora-mixture-experiment
```

The normal corpus-size and hardware gates still apply. The example is a command template,
not evidence that a suitable tokenizer, approved corpus or GPU run currently exists.

The preparation and training integration is text-only. It keeps document
boundaries and is designed to leave room for future modality-specific records,
but does not prepare image/audio/video training batches. Dataset preparation
does not launch training or change model weights.

## Mixture configuration

See `configs/training-data-mixture.example.json`. Missing language/source entries
receive weight 1.0. Weights are positive relative factors, not guaranteed final
sampling proportions. The modern trainer applies the weights during training document selection.
The reported shares remain mathematical expectations; actual sampled proportions
must be measured from a training run before claiming realized balancing.
