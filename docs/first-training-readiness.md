# First Training Readiness Gate

Before AURORA's first real pretraining experiment, run a preflight against a candidate UTF-8 corpus:

```bash
python scripts/prepare_training.py \
  --config configs/tiny.json \
  --data path/to/reviewed-corpus.txt \
  --source "Dataset publisher and source" \
  --license "Exact licence identifier" \
  --permission "Documented basis for this intended training use" \
  --confirm-rights-reviewed \
  --output experiments/training-readiness.json
```

The report checks strict UTF-8 readability, dataset hash and basic audit information, config validity, and whether the corpus can be split into non-overlapping train and validation token streams for the configured context length. It does not start training.

The command reports `ready_for_training_experiment` only when provenance fields are complete, the split is possible, and the operator explicitly confirms that the original terms were reviewed for the intended training use. This confirmation is an operator assertion, not automated legal advice or proof. AI-provider agreement cannot establish copyright permission or replace review of source terms.

If blocked, inspect `blocking_reasons`, correct the dataset/configuration, and rerun. A ready report means only that the mechanical preflight passed; it does not mean the corpus is large, high quality, factually accurate, representative, or sufficient for useful model capability.

The first experiment should remain small and measured: record held-out byte-level loss, dataset hash, configuration, runtime, and a separate test corpus. Do not publish a tiny smoke test as meaningful pretraining.


## Mandatory AAIA approval

The foundation trainer now requires an AAIA gate report for the exact training-mixture bytes. After the mixture has been built, create a candidate metadata JSON using `configs/aaia-learning-candidate.example.json`. Replace the placeholder SHA-256 with the hash of the final training mixture file, document the actual source and permission evidence, and complete privacy, safety, quality and human review. Do not mark a review passed unless it was actually performed.

Run:

```bash
python scripts/run_learning_gate.py \
  --input data/learning-candidates.json \
  --output experiments/aaia-learning-gate.json
```

Only a report with one approved `traditional_training_data` decision matching the exact file hash can be passed to `scripts/train.py --aaia-gate-report` or `scripts/run_first_experiment.py --launch --aaia-gate-report`. If the training file changes by even one byte, generate a fresh review and gate report.
