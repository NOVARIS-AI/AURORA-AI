# First Foundation Experiment Runner

This is the final gate between a reviewed training mixture and the first real AURORA foundation-model experiment.

## 1. Build the mixture first

Follow [Dataset Mixture and Training Preparation](dataset-mixture-and-training-preparation.md). The mixture report must be marked `prepared_not_trained`, and each source must have a current source-hash-bound human review approval.

## 2. Prepare an independent test corpus

Keep a separate test corpus out of the training mixture and out of all training/validation tuning. Register and review it under the appropriate evaluation policy. Register the held-out corpus in the dataset registry with split `test` and intended use `Independent final evaluation only`. The runner accepts that local UTF-8 file as `--test-data`; it verifies the exact registered hash and test split, checks that it is not byte-for-byte identical to the training mixture, and checks that it is long enough for the configured context window.

The model trainer also creates its own validation stream from the training corpus. The independent test corpus is reserved for the final separate evaluation after training.

## 3. Run preflight only

```bash
python scripts/run_first_experiment.py \
  --mixture-report data/training-mixture/mixture-report.json \
  --registry data/manifest.jsonl \
  --review-ledger data/review-ledger.jsonl \
  --config configs/tiny.json \
  --test-data path/to/independent-test-corpus.txt \
  --output experiments/first-training-readiness.json
```

The preflight rechecks:
- mixture report status and train-only safeguards;
- training text and manifest SHA-256 values;
- every selected source's current registry record and source-file hash;
- latest human review approval for foundation pretraining;
- source, licence, and permission metadata;
- every selected manifest row's train split and source membership;
- model config and train/validation split feasibility;
- independent test corpus hash and minimum context length.

No model weights change during preflight.

## 4. Launch only when ready

```bash
python scripts/run_first_experiment.py \
  --mixture-report data/training-mixture/mixture-report.json \
  --registry data/manifest.jsonl \
  --review-ledger data/review-ledger.jsonl \
  --config configs/tiny.json \
  --test-data path/to/independent-test-corpus.txt \
  --launch \
  --steps 1000 \
  --checkpoint checkpoints/aurora-first-foundation.pt \
  --experiment experiments/first-foundation.json
```

The `--launch` flag is deliberately explicit. If training completes, the runner evaluates the checkpoint on the independent test corpus and prints the byte-level loss/perplexity. Keep the checkpoint and experiment record local; model weights and datasets should not be committed to GitHub.

## Interpretation

The first run is a small engineering baseline. It verifies that AURORA's own randomly initialised Transformer can be trained on the prepared data and evaluated on held-out text. Byte-level next-token loss is not a reasoning, factuality, instruction-following, or general-intelligence score. A tiny corpus or short run is not expected to produce a capable assistant.

A review-ledger approval is a human operator attestation, not independent legal certification. The runner does not perform semantic leakage detection, privacy review, factual verification, or legal analysis. Do not proceed if original source terms or intended-use permissions are unclear.
