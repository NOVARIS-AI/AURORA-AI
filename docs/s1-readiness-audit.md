# AURORA S1 readiness audit

Run after building the bounded S1 starter corpus and generating its source review ledger:

```bash
python scripts/audit_s1_readiness.py \
  --registry configs/aurora-s1-master-dataset-registry.json \
  --staged-manifest aurora_s1_corpus/aurora_s1_manifest.json \
  --staged-root . \
  --review-ledger data/frontier-corpus-stream/source-review-ledger.json \
  --report reports/s1-readiness.json \
  --allow-blocked
```

The report checks registry preservation, source-review status, exact six-field shard records, unique sample IDs, safe shard paths, immutable source revisions, UTF-8 integrity, byte-tokenizer round trips, and observed lane coverage. The byte tokenizer maps each UTF-8 byte to one token; its round-trip check is an integrity check, not a tokenizer quality claim.

The mixture section reports observed staged text-byte coverage only. It does not invent sampling weights or claim that observed counts are an appropriate training mixture.

## Preparing a rights-cleared training corpus

The existing `aurora.training_data_pipeline.prepare_foundation_dataset` is the exact-sample-rights-gated preparation path. It requires a source manifest, corpus root, exact-sample rights report with `model_training` scope, and a SentencePiece model. It fingerprints inputs, rejects evaluation contamination and source split leakage, removes exact duplicates from prepared output while retaining an audit ledger, flags near-duplicates for review, records language/source counts, and emits a reproducible dataset fingerprint.

```bash
python -m aurora.training_data_pipeline \
  --manifest path/to/approved-manifest.json \
  --corpus-root path/to/source-corpus \
  --rights-report path/to/exact-sample-rights.json \
  --tokenizer-model path/to/approved-tokenizer.model \
  --mixture-config configs/training-data-mixture.example.json \
  --output-dir data/prepared-foundation
```

The rights report must match exact sample IDs, source IDs, SHA-256 hashes and model-training scope. It is supplied evidence, not an automatic legal determination. A qualified reviewer must verify rights-holder authority, license/permission scope, privacy and quality.

**Important implementation boundary:** the native byte-level Transformer trainer does not yet consume the SentencePiece tokenization output or the emitted sampling weights. This preparation path creates an audited candidate corpus; tokenizer migration and weighted sampling require separate implementation and validation before a production training run.

This audit never authorizes training, approves a dataset, downloads new payloads, or updates model weights. A blocked report is expected while approvals are outstanding.


## Multi-source balanced sampling

The native byte-level trainer now consumes a positive `sampling_weight` on each prepared manifest row. The preparation pipeline can combine explicit lane, modality, language and source weights, plus optional automatic inverse-frequency balancing:

```json
{
  "schema_version": 1,
  "auto_balance": ["lane", "modality", "language", "source"],
  "balance_power": 0.5,
  "lane_weights": {},
  "modality_weights": {},
  "language_weights": {},
  "source_weights": {}
}
```

The automatic factor for a group is `(largest_group_count / group_count) ** balance_power`. A power of 0.5 gives a square-root correction rather than forcing exact equality. Explicit weights multiply these factors. The trainer samples document windows in proportion to their per-document weights; documents remain isolated, and validation/test streams remain separate. Weights do not create absent data or make a source eligible.

Use `configs/training-data-mixture.example.json` as a starting point. The trainer remains byte-tokenized end-to-end (`byte-v1`, vocabulary 256). SentencePiece preparation is not silently mixed into this model because that would require a matching model vocabulary and checkpoint architecture. A tokenizer migration must be a separate, tested model-config/checkpoint change.
