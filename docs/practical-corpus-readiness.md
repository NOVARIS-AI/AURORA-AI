# Practical Track real-corpus readiness

The 1,200-row smoke package is synthetic and permanently marked as not training-authorized. It tests software only. The real Practical Track corpus must be assembled from multiple reviewed sources; do not scale the smoke generator and call that a training corpus.

## Current authorization state

`configs/practical-corpus-source-policy.json` intentionally has an empty `sources` map. The earlier candidate sources (FineWeb-Edu, Dolma, The Stack Smol and The Stack Dedup) are not automatically approved. Public availability, accepting a dataset-hosting site's access terms, or a dataset's existence does not establish permission for model training. Dolma's remote-code loader also remains unreviewed.

A human reviewer must add a source only after checking the exact dataset revision and its component-level license/terms, the permission basis for model training, applicable attribution/notice obligations, privacy and personal-data handling, and any safety exclusions. Record a stable evidence URL or internal evidence reference, reviewer identity, and ISO review date. Set `training_authorized: true` only after that review. Do not invent a blanket license for a mixed dataset.

## Required record metadata

Each JSONL training row must include:
- `metadata.source_id`: key in the source policy;
- `metadata.source_revision`: exact revision matching the register.

The register entry must include `source_revision`, `license_id`, `permission_basis`, `rights_evidence`, `reviewed_by`, `reviewed_at`, `privacy_reviewed: true`, and `training_authorized: true`.

## Run the audit

```bash
python scripts/audit_practical_corpus.py --data-dir ./practical-data
```

The audit checks required splits, JSONL/chat structure, source registration and revision matching, explicit authorization, privacy-review declarations, source diversity, minimum scale, duplicate prompts across splits, evaluation-prompt leakage, and exact SHA-256 fingerprints. It writes `practical_corpus_audit.json`.

The audit is fail-closed. With the repository's empty source register, it must return a blocked report and exit code 2. This is expected until sources are actually reviewed. A passing report means the declared review evidence is complete and the structural gates passed; it is not legal advice, an independent legal certification, or proof of dataset quality.

## Quality work still required

Before training, run additional human and automated checks for answer correctness, harmful or private content, language and domain balance, near-duplicates, benchmark contamination, source concentration, and representative held-out evaluation. Maintain a fixed evaluation set outside every training split. Report the exact corpus revision and audit report alongside every adapter run.

Do not upload candidate data to the private training repository or start Kaggle training until the source register has been reviewed and the audit passes. The Foundation Track and Practical Track remain separate.
