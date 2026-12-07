# Modern foundation pretraining preflight

Run `python scripts/preflight_modern_pretraining.py` with the same config,
SentencePiece model and provenance receipt, prepared corpus manifest, corpus
directory and exact-sample rights report that would be supplied to
`scripts/train_modern_foundation.py`. Both the preflight and training launcher
require `--tokenizer-receipt`; the trainer verifies it again before model creation.

The preflight performs no model initialization, optimizer creation, checkpoint
write or training step. It checks:

- explicit model training authorization in the candidate config;
- required tokenizer, corpus and rights-report files;
- manifest structure, source-isolated splits and exact artifact hashes;
- rights receipts matching every exact sample and declaring model-training scope;
- corpus volume, context coverage and integrity;
- SentencePiece vocabulary compatibility and per-split token context length;
- selected compute device and a CPU efficiency warning.

A successful preflight means only that the supplied technical checks passed and
the run is ready for a separately approved manual launch. The rights verifier
does not authenticate the issuer or independently determine legal permission.

The current research config deliberately sets
`promotion.training_authorized=false`, and its tokenizer is still described as
untrained. The staged 500-row multimodal corpus is not a cleared text-training
manifest. Do not bypass these gates or relabel a smoke test as meaningful
pretraining.


## Reproducible tokenizer provenance

When an exact-sample-cleared text manifest and rights receipt are available,
train SentencePiece using only the training split:

```bash
python scripts/benchmark_tokenizers.py \
  --input path/to/research-sample.txt \
  --output runs/tokenizer/benchmark.json \
  --train-sentencepiece \
  --training-manifest path/to/training-manifest.json \
  --corpus-root path/to/corpus \
  --rights-report path/to/training-rights.json \
  --model-prefix runs/tokenizer/aurora-spm \
  --tokenizer-receipt runs/tokenizer/aurora-spm.receipt.json
```

The tokenizer receipt binds the model and vocabulary hashes to the exact
manifest, rights-report hash, and training-split sample IDs/content hashes. It
does not certify the legal status or authenticity of supplied evidence and
does not authorize model training or tokenizer migration.

## Compute smoke benchmark

Before reserving a training runner, run
`python scripts/benchmark_modern_candidate.py --device auto`. This uses
synthetic inputs, checks finite gradients, and records throughput and peak GPU
memory without an optimizer step or weight update. Repeat at the configured
full context length on the intended GPU before planning a real run.


## Audit staged frontier text before preparation

After downloading the staged corpus workflow artifact, run this read-only audit
before attempting to prepare a text manifest:

```bash
python scripts/audit_frontier_training_readiness.py \
  --manifest data/frontier-corpus-stream/manifest.json \
  --staged-root data/frontier-corpus-stream \
  --context-bytes 4096 \
  --report frontier-training-readiness.json
```

It reports artifact integrity, text-view availability, independent source-context
gate counts, approved text volume, long-document coverage, and source/family/
modality coverage. It does not change any approval, flatten unapproved rows,
create a training manifest, or issue rights receipts. Only records already
passing all four source-context gates contribute to approved text volume.
Exact-sample rights evidence must still be supplied separately for every
prepared sample before tokenizer fitting or model training.


Every corpus workflow build now runs the read-only readiness audit and stores
`training-readiness.json` beside the staged manifest and report. The audit is
non-blocking for staging: a blocked report does not fail corpus collection,
but it never marks the corpus approved. Review this report before preparing any
training manifest.


## First audited 500-row staging snapshot (2026-12-07)

The completed corpus workflow artifact (run `47875578394`) contains 500
metadata/artifact records from 10 successful sources; the gated FineVideo
source did not stage. Independent verification of the downloaded artifact found
all 500 canonical content hashes valid. The current text extractor finds 200
usable text views, approximately 461,837 UTF-8 bytes, and 47 documents longer
than the 4,096-byte context threshold. Those text views come from four sources.
The other records contribute non-text metadata or structured payload views;
binary image/audio/video payloads were not materialized.

None of the 500 rows has all four independent rights, privacy, quality and
training approvals. Therefore approved training text is zero bytes, regardless
of the staged text volume. All source revisions in this snapshot are
`hub-resolved-at-run-time`, not immutable commit hashes. The readiness audit
now reports staged text volume separately from approved text volume and blocks
training readiness when source revisions are not pinned.

This snapshot is a coverage/intake test, not a pretraining corpus. The immediate
data work is to resolve and pin source revisions, complete source-specific and
sample-specific rights/privacy/quality reviews, and expand eligible text well
beyond this small engineering sample.


Every corpus workflow artifact now also contains
`source-review-ledger.json`. It groups samples by exact source/revision and
provides pending review fields for release identity, license/permission evidence,
privacy, quality, contamination, reviewer and rationale. It is a review
checklist only; it cannot approve any sample or replace the exact-sample rights
receipt.
