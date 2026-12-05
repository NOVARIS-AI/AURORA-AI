# AURORA Dataset Registry

The registry is the first structured record of the **Knowledge Ocean**: it records
which local datasets AURORA has considered, where they came from, what rights
information was supplied, and which experimental split they are intended for.

## Register a dataset

First audit the corpus:

```bash
python scripts/audit_dataset.py --data data/example.txt
```

Then register it with documented provenance:

```bash
python scripts/register_dataset.py \
  --data data/example.txt \
  --source "Publisher or exact source" \
  --license "Exact licence identifier" \
  --permission "Documented permission basis for this use" \
  --intended-use "Foundation-model pretraining" \
  --split train
```

The append-only JSONL manifest defaults to `data/manifest.jsonl`. Each record
contains a manifest version, registration timestamp, dataset path and SHA-256,
intended split and use, provenance claims, and a compact audit summary.

Allowed splits are `train`, `validation`, `test`, and `knowledge`. The same
exact content hash cannot be registered twice, even under a different filename
or split. This prevents accidental exact-file leakage across train/validation/test.
It does not detect paraphrases, partial overlap, or semantically similar content.

## Important limits

- Registration requires non-empty source, licence, and permission-basis fields.
- These are claims supplied by the operator; the registry does not independently
  verify them or interpret legal terms.
- Every record remains `requires_human_review`. Registration is not legal clearance.
- A dataset must be non-empty valid UTF-8 text.
- The registry is append-only through this command. Correct mistakes by reviewing
  the manifest and creating a deliberate, auditable correction workflow; do not
  silently overwrite historical records.
- The manifest records a local path, not a copy of the dataset. Keep the source
  file stable and re-audit its hash before training.

This is local dataset governance, not internet crawling. AURORA does not yet
discover or download web sources automatically.
