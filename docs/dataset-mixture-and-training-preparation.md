# Dataset Mixture and Training Preparation v1

This stage converts reviewed, curated training documents into a reproducible plain-text training mixture. It does not start model training.

## Pipeline

1. Register each local corpus with exact source, licence and permission metadata.
2. Curate registered train/validation/test sources separately.
3. Run the dataset quality analyser on the train manifest.
4. Human-review the source terms and intended use. Record the decision against the exact registered source hash:
   ```bash
   python scripts/review_dataset.py \
     --registry data/manifest.jsonl \
     --ledger data/review-ledger.jsonl \
     --dataset-sha256 EXACT_REGISTERED_SOURCE_SHA256 \
     --reviewer "Reviewer name or role" \
     --review-basis "Exact licence and permission checks performed" \
     --decision approved
   ```
   Use `rejected` to record a rejection. A later decision supersedes an earlier one for that source and scope.
5. Copy `configs/training-mixture.example.json` to a working config. Replace the example key with exact registered **train** source hashes, set positive weights, choose a target document count, and set a deterministic seed.
6. Build the mixture:
   ```bash
   python scripts/build_training_mixture.py \
     --registry data/manifest.jsonl \
     --train-manifest data/curated/train.manifest.jsonl \
     --quality-report data/curated/train-quality.json \
     --review-ledger data/review-ledger.jsonl \
     --config configs/training-mixture.json \
     --output-dir data/training-mixture
   ```

## Output

- `train-mixture.txt`: UTF-8 text corpus ready to pass to the existing training preflight.
- `train-mixture.manifest.jsonl`: document/source IDs, source hashes, quality signals and applied mixture weight.
- `mixture-report.json`: selected counts, per-source quotas, review decisions, quality flags, seed and safeguards.

The v1 sampler allocates the requested number of documents in proportion to configured weights, subject to each source's available document count. It samples without replacement, never silently oversamples, and deterministically interleaves selected documents. If a source lacks enough documents to satisfy the requested target, preparation fails instead of changing the requested mixture invisibly.

## Hard gates

- Only sources registered in the train split may be selected.
- Every selected source must have a latest explicit `approved` review-ledger decision scoped to `foundation_pretraining`.
- Every selected document must be in the curated train manifest and have a matching quality-report entry.
- Document text hashes are recomputed; exact duplicates in the selected mixture are rejected.
- Validation and test data are never read by this engine.
- Quality flags are reported, not silently discarded or treated as truth.
- Rejected or pending sources cannot enter the mixture.

A review-ledger approval is a documented human operator attestation, not legal advice or independent proof that a dataset is lawful to use. If licence terms or permissions are unclear, do not approve the source; ask a qualified adult or rights holder for help. The pipeline does not screen personal data, harmful content, factual accuracy, or semantic leakage.

## Training status

A successful run means **prepared_not_trained**. It creates no checkpoint and changes no model weights. The next step is to run the existing first-training readiness gate on the generated corpus, then separately decide whether to launch a small, measured foundation-training experiment.
