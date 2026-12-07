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
- `dataset-fingerprint.json`: deterministic hash inputs for reproducibility.
- `mixture-simulation.json`: expected document-sampling shares implied by the configured weights.
- `duplicate-ledger.json`: exact and normalized-text duplicate provenance.
- `near-duplicate-review.json`: SimHash similarity flags; advisory only, never auto-dropped.
- `contamination-report.json`: evaluation fingerprint matches. Any match blocks manifest emission.
- `preparation-report.json`: token/language/source/split counts and rights receipt result.

Language labels come only from explicit `language` or `language_code` metadata;
otherwise they remain `und` (undetermined). No country or language is inferred.
The mixture configuration produces per-sample weights and experiment metadata.
**The current training sampler does not yet consume those weights**; this stage
does not claim that weighted sampling has been applied or that mixture experiments
have trained a model.

The current implementation is text-only. It keeps document boundaries and is
designed to leave room for future modality-specific records, but does not prepare
image/audio/video training batches. It does not launch training or change model
weights.

## Mixture configuration

See `configs/training-data-mixture.example.json`. Missing language/source entries
receive weight 1.0. Weights are positive relative factors, not guaranteed final
sampling proportions. A later sampler integration and measured training runs are
required before claiming realized balancing.
